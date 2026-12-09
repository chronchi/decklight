#!/usr/bin/env python3
"""Play-metric audit (plan Track A1): score every metric we have, and new per-decision metrics, on the
existing logs with the five validity tests of docs/plans/2026-11-17-behaviour-metrics.md.

Populations (all JSONL.gz, one game per line, decision = [seat, turn, msg, pick, turn_player, phase, chain,
[lp0, lp1], opts=(kind, code, location), v(, p_pick, argmax, p_max | 6 concession probs)]):
  humans  runs/va-20261117/logs                4,526 trainable MyCard games (v = human value)
  bots    runs/botva-20261117/logs + botva-t1   X, Y, H12k, H17k, H22k (+ H12k-t1), self-play
  conc    runs/paired-t2-20261120-0646/behaviour/s*  tw40 vs x0040, v + 6 concession probabilities

Sections (markers) are SEC0..SEC8; the report quotes them.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/metrics/play_metrics.py [--limit N] > runs/wsp-metrics/audit.txt
Exit 3: a population has no game, or a metric's numbers are impossible (NaN mean, 0 rows).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
IDLE, BATTLE, CHAIN = 0xB, 0xA, 0x10
HAND, MZONE, SZONE, GRAVE, REMOVED, DECK, EXTRA = 0x2, 0x4, 0x8, 0x10, 0x20, 0x1, 0x40
PLAYS = {"activate", "summon", "spsummon"}
BOARD_ADD = {"summon", "spsummon", "mset", "sset"}
FETCH = {DECK, GRAVE, REMOVED}
OTHER_TURN = 4  # HEADS index: P(the opponent concedes this turn), from the picker's view

# metrics whose "more" direction is good; -1 means less is better
RATES = {
    "opp-turn activate rate": ("opp_act", "opp_live", +1),
    "hand-trap use rate (opp turn)": ("hand_act", "hand_live", +1),
    "own-turn chain activate rate": ("own_act", "own_live", +1),
    "main phase ended with plays left": ("early_end", "idle", -1),
    "attack when able": ("atk", "atk_live", +1),
}


def half_of(name: str) -> int:
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 2


def bucket(k: int) -> str:
    return "0" if k == 0 else "1" if k == 1 else "2-3" if k <= 3 else "4-7" if k <= 7 else "8+"


def tbucket(t: int) -> str:
    return "T1" if t == 1 else "T2" if t == 2 else "T3-4" if t <= 4 else "T5-6" if t <= 6 else "T7+"


# ---------------------------------------------------------------- statistics


def matched(ua, ub, min_cell=20):
    """Matched mean difference: cells keyed alike; a = treatment, b = control. Weighted by cell size, with a
    game-clustered SE from influence functions. Returns (diff, se, n, per-cell rows)."""
    keys = [k for k in ua if k in ub and len(ua[k]) >= min_cell and len(ub[k]) >= min_cell]
    N = sum(len(ua[k]) + len(ub[k]) for k in keys)
    if not N:
        return float("nan"), float("nan"), 0, []
    diff = 0.0
    infl = defaultdict(float)
    out = []
    for k in keys:
        a, b = ua[k], ub[k]
        ma = sum(x for _, x in a) / len(a)
        mb = sum(x for _, x in b) / len(b)
        w = (len(a) + len(b)) / N
        diff += w * (ma - mb)
        out.append((k, len(a), len(b), ma, mb, ma - mb))
        for g, x in a:
            infl[g] += w * (x - ma) / len(a)
        for g, x in b:
            infl[g] -= w * (x - mb) / len(b)
    return diff, math.sqrt(sum(v * v for v in infl.values())), N, out


def v_edges(values, nb=5):
    """Quintile cut points of v (or any score) for stratified matching."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return []
    return [v[int(len(v) * i / nb)] for i in range(1, nb)]


def int_cells(games, hand_only, edges=None):
    """Interrupt windows grouped by (k bucket, turn bucket, seat [, v quintile]) for the matched difference."""
    cells = defaultdict(lambda: {"used": [], "passed": []})
    for g in games:
        for w in g["intr"]:
            if hand_only and not w["hand"]:
                continue
            vb = sum(w["v"] > e for e in edges) if edges else 0
            key = (bucket(w["k"]), tbucket(w["turn"]), w["seat"], vb)
            cells[key]["used" if w["used"] else "passed"].append((g["gid"], w["rest"]))
    return cells


def arms_in_order(bots):
    """The known arms first (ladder order), then any --arm extras alphabetically."""
    known = ("X", "Y", "H12k", "H17k", "H22k", "H12k-t1", "joint150", "tw40")
    return [k for k in known if k in bots] + sorted(k for k in bots if k not in known)


def arm_metrics(games):
    """The metrics that passed, for one population of games (a ladder row). All values are strings."""
    meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"], "half": g["half"]}
            for g in games}
    out: dict[str, str] = {"games": str(len(games))}
    # N2: plays prevented per used hand window, matched on k x turn x seat x v quintile
    edges = v_edges([w["v"] for g in games for w in g["intr"]])
    cells = int_cells(games, True, edges)
    d, se, n, _ = matched({k: c["used"] for k, c in cells.items()},
                          {k: c["passed"] for k, c in cells.items()}, min_cell=10)
    out["N2 prevented/window"] = f"{d:+.2f}+-{se:.2f}" if n >= 200 and math.isfinite(d) else "-"
    cmean = {k: sum(x for _, x in c["passed"]) / len(c["passed"]) for k, c in cells.items() if c["passed"]}
    per = {}
    for g in games:
        val = []
        for s in (0, 1):
            xs = []
            for w in g["intr"]:
                if w["seat"] != s or not w["used"] or not w["hand"]:
                    continue
                vb = sum(w["v"] > e for e in edges)
                mp = cmean.get((bucket(w["k"]), tbucket(w["turn"]), w["seat"], vb))
                if mp is not None:
                    xs.append(mp - w["rest"])
            val.append(sum(xs) / len(xs) if xs else None)
        per[g["gid"]] = tuple(val)
    out["N2 paired win"] = paired(per, meta, +1)["all"][0] if sum(
        1 for v in per.values() if v[0] is not None and v[1] is not None) >= 30 else "-"
    # opp-chain: VA gap (chain 0) and the v-conditioned winner-minus-loser
    a = [(g["gid"], w[2]) for g in games for w in g["windows"]
         if w[0] == "opp-chain w (chain 0)" and w[1] == "activate" and w[2] is not None]  # fmt: skip
    b = [(g["gid"], w[2]) for g in games for w in g["windows"]
         if w[0] == "opp-chain w (chain 0)" and w[1] == "pass" and w[2] is not None]  # fmt: skip
    d, se = diff_stats(a, b)
    out["opp-chain VA gap"] = f"{d:+.2f}+-{se:.2f}" if len(a) >= 30 and len(b) >= 30 else "-"
    wedges = v_edges([w[6] for g in games for w in g["windows"] if w[0] == "opp-chain w (chain 0)"])
    rows = []
    for g in games:
        for w in g["windows"]:
            if w[0] != "opp-chain w (chain 0)":
                continue
            vb = sum(w[6] > e for e in wedges)
            rows.append((g["gid"], (vb, w[4], tbucket(w[5])), g["winner"] == w[4], float(w[1] == "activate")))
    t, se, n = strat(rows)
    out["opp-chain conditioned"] = f"{t:+.3f}+-{se:.3f}" if n >= 200 else "-"
    # hand-trap timing gaps
    for k in ("k=1", "k=2-3"):
        u = [(g["gid"], w[2]) for g in games for w in g["windows"]
             if w[0] == f"hand-trap w {k}" and w[1] == "used" and w[2] is not None]  # fmt: skip
        p_ = [(g["gid"], w[2]) for g in games for w in g["windows"]
              if w[0] == f"hand-trap w {k}" and w[1] == "passed" and w[2] is not None]  # fmt: skip
        if len(u) >= 30 and len(p_) >= 30:
            d, se = diff_stats(u, p_)
            out[f"hand-trap {k} gap"] = f"{d:+.2f}+-{se:.2f}"
        else:
            out[f"hand-trap {k} gap"] = "-"
    # economy and N1: per-side paired win rates
    def per_side(expr, min_turns=1):
        per = {}
        for g in games:
            val = []
            for s in (0, 1):
                xs = [expr(tr) for tr in g["turns"] if tr["seat"] == s and expr(tr) is not None]
                val.append(sum(xs) / len(xs) if len(xs) >= min_turns else None)
            per[g["gid"]] = tuple(val)
        return per

    for name, key, direction in (("cards fetched/turn", "fetched", +1), ("damage/turn", "dmg", +1),
                                 ("board adds/turn", "adds", +1)):
        out[name] = paired(per_side(lambda tr, k=key: tr[k]), meta, direction)["all"][0]
    # N1: turn-level VA, early end at p plays vs continued from p, matched on (p, v quintile)
    tedges = v_edges([tr["v0"] for g in games for tr in g["turns"] if tr["va"] is not None])
    ua, ub = defaultdict(list), defaultdict(list)
    for g in games:
        for tr in g["turns"]:
            if tr["va"] is None:
                continue
            vb = sum(tr["v0"] > e for e in tedges)
            if tr["kind"] == "ended with plays left" and tr["plays_at_end"] is not None:
                ua[(tr["plays_at_end"], vb)].append((g["gid"], tr["va"]))
            elif tr["kind"] == "played out (no early end)":
                for p in range(min(tr["plays"], 4)):
                    ub[(p, vb)].append((g["gid"], tr["va"]))
    d, se, n, _ = matched(ua, ub, min_cell=10)
    out["N1 early-vs-continue"] = f"{d:+.2f}+-{se:.2f}" if n >= 200 else "-"
    out["n windows"] = str(sum(len(g["windows"]) for g in games))
    return out


def stats(rows):
    """n, mean, game-clustered SE of (game, x) rows."""
    n = len(rows)
    if n < 2:
        return n, (rows[0][1] if n else float("nan")), float("nan")
    m = sum(x for _, x in rows) / n
    by = defaultdict(float)
    for g, x in rows:
        by[g] += x - m
    return n, m, math.sqrt(sum(s * s for s in by.values())) / n


def difference_estimate(rows_a, rows_b):
    """Difference of means with each arm's own denominator and shared game clusters."""
    na, nb = len(rows_a), len(rows_b)
    if not na or not nb:
        return {"difference": None, "se": None, "se_legacy": None, "n_a": na, "n_b": nb}
    ma = sum(x for _, x in rows_a) / na
    mb = sum(x for _, x in rows_b) / nb
    a, b = defaultdict(float), defaultdict(float)
    for game, value in rows_a:
        a[game] += value - ma
    legacy = a.copy()
    for game, value in rows_b:
        b[game] += value - mb
        legacy[game] -= value - mb
    games = dict.fromkeys([*a, *b])
    se = math.sqrt(sum((a[g] / na - b[g] / nb)**2 for g in games)) if len(games) > 1 else None
    se_legacy = math.sqrt(sum(residual**2 for residual in legacy.values())) / na if min(na, nb) >= 2 else None
    return {"difference": ma - mb, "se": se, "se_legacy": se_legacy, "n_a": na, "n_b": nb}


def diff_stats(rows_a, rows_b):
    """Historical tuple used by the audit scripts. New consumers use difference_estimate."""
    result = difference_estimate(rows_a, rows_b)
    if result["se_legacy"] is None:
        return float("nan"), float("nan")
    return result["difference"], result["se_legacy"]


def strat(rows):
    """Within-stratum difference of a between the winning and the losing side, with a game-clustered SE.
    rows = (game, stratum, won, a).  Strata are weighted by their size, so the estimate is the population-
    weighted average within-stratum contrast; the game cluster keeps a game's decisions together."""
    cells = defaultdict(lambda: [[], []])
    for g, s, won, a in rows:
        cells[s][0 if won else 1].append((g, a))
    used = {s: c for s, c in cells.items() if c[0] and c[1]}
    den = sum(len(c[0]) + len(c[1]) for c in used.values())
    if not den:
        return float("nan"), float("nan"), 0
    num = 0.0
    infl = defaultdict(float)
    for s, (w1, w0) in used.items():
        n1, n0 = len(w1), len(w0)
        m1 = sum(a for _, a in w1) / n1
        m0 = sum(a for _, a in w0) / n0
        n = n1 + n0
        num += (n / den) * (m1 - m0)
        for g, a in w1:
            infl[g] += (n / den) * (a - m1) / n1
        for g, a in w0:
            infl[g] -= (n / den) * (a - m0) / n0
    return num, math.sqrt(sum(v * v for v in infl.values())), sum(len(c[0]) + len(c[1]) for c in used.values())


def paired(per_game, meta, direction=+1):
    """Win rate of the side with the higher metric (direction -1 flips it) in games where both sides have a
    value; returns dict of seat-stratified estimates by split."""
    out = {}

    def run(sel, tag):
        strat_hi = defaultdict(lambda: [0, 0])  # first-of-game 0/1 -> n, wins
        for gid, (v0, v1) in per_game.items():
            m = meta.get(gid)
            if m is None or v0 is None or v1 is None or not sel(m):
                continue
            d = (v0 - v1) * direction
            if d == 0:
                continue
            hi = 0 if d > 0 else 1
            key = 0 if hi == m["first"] else 1
            strat_hi[key][0] += 1
            strat_hi[key][1] += hi == m["winner"]
        ns = [strat_hi[k][0] for k in (0, 1)]
        ps = [strat_hi[k][1] / strat_hi[k][0] if strat_hi[k][0] else float("nan") for k in (0, 1)]
        n = sum(ns)
        if not n:
            out[tag] = ("-", 0)
            return
        # seat-balanced: mean of the two seat strata; its SE from the disjoint strata
        est = [p for p in ps if not math.isnan(p)]
        mean = sum(est) / len(est)
        var = sum((p * (1 - p) / nn) for p, nn in zip(ps, ns) if nn) / len(est) ** 2
        out[tag] = (f"{mean:.1%} +-{math.sqrt(var) * 100:.1f}", n)
        out[tag + " first"] = (f"{ps[0]:.1%}", ns[0])
        out[tag + " second"] = (f"{ps[1]:.1%}", ns[1])

    run(lambda m: True, "all")
    run(lambda m: m["half"] == 0, "half0")
    run(lambda m: m["half"] == 1, "half1")
    run(lambda m: not m["sur"], "LP-0 only")
    run(lambda m: m["sur"], "surrender only")
    return out


def fmt_pair(label, d):
    parts = []
    for k in ("all", "all first", "all second", "half0", "half1", "LP-0 only", "surrender only"):
        v, n = d.get(k, ("-", 0))
        parts.append(f"{k} {v} n{n}")
    return f"{label:44s} " + " | ".join(parts)


# ---------------------------------------------------------------- per game


def analyse(g, pop, conc=False):
    """All records of one game: per-side counters, turn records, decision windows, interrupt windows."""
    d = g["decisions"]
    if not d or len(d[0]) < 10:
        raise SystemExit(f"ALERT play_metrics: {g.get('file')} has no v (run behaviour_log.py --value)")
    winner, first, sur = g["winner"], g["first"], g["end_lp"][1 - g["winner"]] > 0
    gid = f"{pop}:{g['file']}"
    pil = g.get("pilots") or [g.get("arm"), g.get("arm")]
    counter = [Counter(), Counter()]
    held, used = [set(), set()], [set(), set()]
    own_turns = [set(), set()]
    # per-turn state
    turn_seen = Counter()  # (turn, tp) -> plays by the turn player
    # decisions as lightweight tuples
    dec = []
    for x in d:
        seat, t, msg, pick, tp, ph, ch, lp = x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
        opts = x[8]
        picked = opts[pick] if 0 <= pick < len(opts) else ("?", 0, 0)
        kinds = [o[0] for o in opts]
        v = x[9]
        cx = x[10][OTHER_TURN] if conc and len(x) > 10 else None
        dec.append((seat, t, msg, pick, tp, ph, ch, lp, opts, picked, kinds, v, cx))
    # value added, as the internal value-added audit
    lp0 = g["end_lp"][1 - winner] <= 0
    va = []
    for i, x in enumerate(dec):
        if i + 1 < len(dec):
            nx = dec[i + 1]
            va.append((nx[11] if nx[0] == x[0] else -nx[11]) - x[11])
        else:
            va.append(((1.0 if x[0] == winner else -1.0) - x[11]) if lp0 else None)
    # critic change: same-seat, same-turn change of P(the opponent concedes this turn). Across seats the value
    # is not comparable (the picker's "opponent" changes), so those pairs are dropped; and x is per turn, so
    # a pair must stay inside one turn.
    xa = []
    for i, x in enumerate(dec):
        xa.append(None)
        if not conc:
            continue
        for j in range(i + 1, len(dec)):
            nx = dec[j]
            if nx[1] != x[1]:
                break
            if nx[0] == x[0] and nx[12] is not None and x[12] is not None:
                xa[i] = nx[12] - x[12]
                break
    # windows, turn records, interrupts
    windows = []  # (kind, choice, va, xa, seat, turn, v, picked_loc)
    plays_before = Counter()
    turn_first_v = [dict(), dict()]  # seat -> turn -> v of its first decision
    turn_any = [dict(), dict()]
    for i, (seat, t, msg, pick, tp, ph, ch, lp, opts, picked, kinds, v, cx) in enumerate(dec):
        own = seat == tp
        if own:
            own_turns[seat].add(t)
            turn_first_v[seat].setdefault(t, v)
            turn_any[seat][t] = i
        c = counter[seat]
        if not own and msg == CHAIN and picked[0] == "activate":
            c["hit_taken"] += 0  # kept for symmetry; hit_on is per turn player below
        if own and picked[0] in PLAYS:
            turn_seen[(t, tp)] += 1
            plays_before[(t, tp)] += 1
        w = None
        if not own and msg == CHAIN and "activate" in kinds:
            hand = any(o[0] == "activate" and o[2] == HAND for o in opts)
            if hand:
                k = plays_before[(t, tp)]
                used_hand = picked[0] == "activate" and picked[2] == HAND
                w = (f"hand-trap w k={bucket(k)}", "used" if used_hand else "passed")
            else:
                w = (f"opp-chain w (chain {min(ch, 2)})", "activate" if picked[0] == "activate" else "pass")
        elif own and msg == CHAIN and "activate" in kinds:
            w = ("own-chain window", "activate" if picked[0] == "activate" else "pass")
        elif own and msg == IDLE and set(kinds) & PLAYS:
            ch_ = picked[0]
            w = ("own main phase", "play" if ch_ in PLAYS else "end" if ch_ in ("to_end", "to_battle")
                 else "set" if ch_ in ("mset", "sset") else "other")  # fmt: skip
        elif own and msg == BATTLE and "attack" in kinds:
            w = ("battle window", "attack" if picked[0] == "attack" else "no attack")
        if w:
            windows.append((w[0], w[1], va[i], xa[i], seat, t, v, picked[2]))
        # behaviour counters (behaviour_metrics.py)
        if msg == CHAIN and "activate" in kinds:
            k = "own" if own else "opp"
            c[f"{k}_live"] += 1
            c[f"{k}_act"] += picked[0] == "activate"
            hand = {o[1] for o in opts if o[0] == "activate" and o[2] == HAND}
            if hand and not own:
                c["hand_live"] += 1
                hit = picked[0] == "activate" and picked[2] == HAND
                c["hand_act"] += hit
                held[seat] |= hand
                if hit:
                    used[seat].add(picked[1])
        elif msg == IDLE and own:
            c["idle"] += 1
            if picked[0] in ("to_end", "to_battle") and set(kinds) & PLAYS:
                c["early_end"] += 1
        elif msg == BATTLE and own and "attack" in kinds:
            c["atk_live"] += 1
            c["atk"] += picked[0] == "attack"
    for s in (0, 1):
        counter[s]["hand_held"] = len(held[s] - used[s])
        counter[s]["own_turns"] = len(own_turns[s])
    # turns: v at my first decision -> v at the other side's next-decision view (win chance change, win_pts),
    # board adds / hand spent / fetched / damage, end kind
    turns = []
    for s in (0, 1):
        for t in sorted(turn_first_v[s]):
            v0 = turn_first_v[s][t]
            idx = [i for i, x in enumerate(dec) if x[1] == t]
            own_idx = [i for i in idx if dec[i][0] == s]
            adds = spent = fetch_ = 0
            plays = 0
            early = had_choice = False
            plays_at_end = None
            xs = []  # (v, x) of my own decisions this turn, for the turn-level critic comparison
            for i in own_idx:
                seat, _t, msg, pick, tp, ph, ch, lp, opts, picked, kinds, v, cx = dec[i]
                if cx is not None:
                    xs.append((v, cx))
                if msg == IDLE and set(kinds) & PLAYS:
                    had_choice = True
                    if picked[0] in ("to_end", "to_battle"):
                        early = True
                        if plays_at_end is None:
                            plays_at_end = plays
                if picked[0] in BOARD_ADD:
                    adds += 1
                if picked[0] == "activate" and picked[2] in (HAND, EXTRA):
                    spent += 1
                if picked[0] == "select" and picked[2] in FETCH:
                    fetch_ += 1
                if picked[0] in PLAYS:
                    plays += 1
            lp_start = dec[idx[0]][7][1 - s]  # opponent LP at the turn's first decision
            lp_end = min(dec[i][7][1 - s] for i in idx)  # opponent's LP low point within my turn
            dmg = max(0, lp_start - lp_end)
            after = [i for i, x in enumerate(dec) if x[1] > t]
            if after:
                nx = dec[after[0]]
                v1 = nx[11] if nx[0] == s else -nx[11]
            else:
                v1 = (1.0 if s == winner else -1.0) if lp0 else None
            if early:
                end_kind = "ended with plays left"
            elif had_choice:
                end_kind = "played out (no early end)"
            elif plays:
                end_kind = "plays, no idle choice"
            else:
                end_kind = "no play available"
            turns.append({"seat": s, "turn": t, "v0": v0, "v1": v1, "va": None if v1 is None else v1 - v0,
                          "kind": end_kind, "plays": plays, "adds": adds, "spent": spent, "fetched": fetch_,
                          "dmg": dmg, "early": early, "had_choice": had_choice, "game_end": not after,
                          "sur": sur, "plays_at_end": plays_at_end,
                          "dv_turn": (xs[-1][0] - xs[0][0]) if len(xs) >= 2 else None,
                          "dx_turn": (xs[-1][1] - xs[0][1]) if len(xs) >= 2 else None})  # fmt: skip
    # interrupt windows: opponent-turn chain windows offering an activation; k = turn-player plays before,
    # rest = plays the turn player still makes after the window (this turn)
    total = plays_before
    intr = []
    seen = Counter()
    for i, (seat, t, msg, pick, tp, ph, ch, lp, opts, picked, kinds, v, cx) in enumerate(dec):
        own = seat == tp
        if own and picked[0] in PLAYS:
            seen[(t, tp)] += 1
        if own or msg != CHAIN or "activate" not in kinds:
            continue
        k = seen[(t, tp)]
        hand = any(o[0] == "activate" and o[2] == HAND for o in opts)
        rest = total[(t, tp)] - k
        intr.append({"seat": seat, "turn": t, "k": k, "rest": rest, "hand": hand,
                     "used": picked[0] == "activate", "won": seat == winner,
                     "v": v, "va": va[i]})  # fmt: skip
    return {"gid": gid, "file": g["file"], "pop": pop, "winner": winner, "first": first, "sur": sur,
            "half": half_of(g["file"]), "counter": counter, "turns": turns, "windows": windows,
            "intr": intr, "pil": pil, "turns_n": g["turns"],
            "pairs": [(v, x) for v, x in zip(va, xa) if v is not None and x is not None],
            "ndec": len(dec)}  # fmt: skip


def load(pop, paths, limit=None):
    games = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                games.append(analyse(json.loads(line), pop, conc=pop == "conc"))
                if limit and len(games) >= limit:
                    return games
    return games


# ---------------------------------------------------------------- report helpers


def section(title):
    print(f"\n#### {title}", flush=True)


def va_cells(games, window, choice, va_filter=None):
    rows = [(g["gid"], w[2]) for g in games for w in g["windows"]
            if w[0] == window and w[1] == choice and w[2] is not None]
    if va_filter:
        rows = [r for r in rows if va_filter(r)]
    return rows


def va_table(games, window, choices, label=""):
    section(f"VA {window} {label}")
    for sp_name, sel in (("all", lambda g: True), ("half0", lambda g: g["half"] == 0),
                         ("half1", lambda g: g["half"] == 1), ("sur", lambda g: g["sur"]),
                         ("LP-0", lambda g: not g["sur"])):
        parts = []
        for ch in choices:
            rows = [(g["gid"], w[2]) for g in games if sel(g) for w in g["windows"]
                    if w[0] == window and w[1] == ch and w[2] is not None]  # fmt: skip
            n, m, se = stats(rows)
            if n >= 50:
                parts.append(f"{ch} {m:+.3f}+-{se:.3f} n={n}")
        if parts:
            print(f"  {sp_name:5s} " + " | ".join(parts), flush=True)


def va_by_seat(games, window, choices):
    parts = []
    for seat in (0, 1):
        seg = []
        for ch in choices:
            rows = [(g["gid"], w[2]) for g in games for w in g["windows"]
                    if w[0] == window and w[1] == ch and w[4] == seat and w[2] is not None]  # fmt: skip
            n, m, se = stats(rows)
            if n >= 50:
                seg.append(f"{ch} {m:+.3f}+-{se:.3f} n={n}")
        if seg:
            parts.append(f"seat{seat}: " + " | ".join(seg))
    print("  " + "   ".join(parts), flush=True)


def va_by_vbin(games, window, choices, nb=5):
    """test 4 for a value gap: does the choice still pay inside bins of v at the window?"""
    allv = [w[6] for g in games for w in g["windows"] if w[0] == window and w[2] is not None]
    if not allv:
        return
    allv.sort()
    edges = [allv[int(len(allv) * i / nb)] for i in range(1, nb)]
    parts = []
    for b in range(nb):
        seg = []
        for ch in choices:
            rows = []
            for g in games:
                for w in g["windows"]:
                    if w[0] != window or w[1] != ch or w[2] is None:
                        continue
                    bi = sum(w[6] > e for e in edges)
                    if bi == b:
                        rows.append((g["gid"], w[2]))
            n, m, se = stats(rows)
            if n >= 50:
                seg.append(f"{ch} {m:+.3f}+-{se:.3f} n={n}")
        if seg:
            parts.append(f"vbin{b} (" + " | ".join(seg) + ")")
    print("  " + "\n  ".join(parts), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="max games per population (smoke)")
    ap.add_argument("--skip-conc", action="store_true")
    ap.add_argument("--arm", action="append", metavar="LABEL=DIR",
                    help="extra population: a log file or a directory of *.jsonl.gz, scored as an arm")
    a = ap.parse_args()

    human_dirs = sorted((ROOT / "runs/va-20261117/logs").glob("*.jsonl.gz"))
    bot_files = sorted((ROOT / "runs/botva-20261117/logs").glob("*.jsonl.gz")) + sorted(
        (ROOT / "runs/botva-t1-20261117/logs").glob("*.jsonl.gz"))
    conc_files = sorted((ROOT / "runs/paired-t2-20261120-0646/behaviour").glob("s*/*.jsonl.gz"))
    if not human_dirs or not bot_files:
        print("ALERT play_metrics: human or bot logs missing", flush=True)
        return 3
    # held-out check on the human logs (all trainable)
    names = []
    for p in human_dirs:
        with gzip.open(p, "rt") as f:
            for line in f:
                names.append(json.loads(line)["file"])
    sys.path.insert(0, str(ROOT / "src"))
    from decklight.mycard.split import is_heldout

    bad = [n for n in names if is_heldout(n)]
    if bad:
        print(f"ALERT play_metrics: {len(bad)} held-out games in the human logs (e.g. {bad[:3]})", flush=True)
        return 3
    print(f"human logs: {len(names)} games, 0 held-out", flush=True)

    humans = load("humans", human_dirs, a.limit)
    print(f"SEC0 humans {len(humans)} games, {sum(g['ndec'] for g in humans)} decisions", flush=True)
    bots = defaultdict(list)
    for p in bot_files:
        lab = p.name.replace(".jsonl.gz", "")
        bots[lab] = load(lab, [p], a.limit)
        print(f"SEC0 bot {lab} {len(bots[lab])} games, {sum(g['ndec'] for g in bots[lab])} decisions",
              flush=True)
    for spec in a.arm or []:
        lab, _, d = spec.partition("=")
        d = Path(d)
        files = [d] if d.is_file() else sorted(d.glob("*.jsonl.gz"))
        if not lab or not files:
            print(f"ALERT play_metrics: --arm {spec} has no {d}/*.jsonl.gz", flush=True)
            return 3
        if lab in bots:
            print(f"ALERT play_metrics: --arm {lab} duplicates a built-in arm", flush=True)
            return 3
        bots[lab] = load(lab, files, a.limit)
        print(f"SEC0 arm {lab} {len(bots[lab])} games, {sum(g['ndec'] for g in bots[lab])} decisions "
              f"from {d}", flush=True)
    conc = []
    if not a.skip_conc:
        # tw40 / x0040: one population, each game's two pilots are the two arms (paired deals)
        for p in conc_files:
            conc += load("conc", [p], a.limit)
        print(f"SEC0 conc {len(conc)} games, {sum(g['ndec'] for g in conc)} decisions", flush=True)

    # ---- SEC1: rate metrics (inventory), paired within game
    section("SEC1 rate metrics, paired within game (win rate of the side with more of it, direction applied)")
    for pop_name, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"], "half": g["half"]}
                for g in games}
        print(f"  -- {pop_name}")
        for name, (num, den, direction) in RATES.items():
            per = {}
            for g in games:
                vals = []
                for s in (0, 1):
                    c = g["counter"][s]
                    vals.append(c.get(num, 0) / c[den] if c.get(den, 0) >= 2 else None)
                per[g["gid"]] = tuple(vals)
            print("   " + fmt_pair(name, paired(per, meta, direction)), flush=True)
        per = {}
        for g in games:
            per[g["gid"]] = (g["counter"][0]["hand_held"], g["counter"][1]["hand_held"])
        print("   " + fmt_pair("hand traps held unused (count)", paired(per, meta, -1)), flush=True)

    # ladder: the same rates per bot arm (test 3: does the metric order with strength?)
    section("SEC1b rate metrics by bot arm (ladder; X<Y head-to-head, H12k<H17k<H22k by held-out accuracy)")
    print(f"  {'arm':8s} " + " ".join(f"{n:34.34s}" for n in RATES))
    for lab in arms_in_order(bots):
        games = bots[lab]
        cells = []
        for name, (num, den, _d) in RATES.items():
            nu = sum(g["counter"][s].get(num, 0) for g in games for s in (0, 1))
            de = sum(g["counter"][s].get(den, 0) for g in games for s in (0, 1))
            cells.append(f"{nu / de:6.1%} (n={de})" if de else "-")
        print(f"  {lab:8s} " + " ".join(f"{c:34s}" for c in cells), flush=True)

    # ---- SEC2: win chance change (win_pts) metrics (inventory)
    section("SEC2 win chance change per decision (win_pts = 50 x dv pp; 0.1 v ~ 5 pp), existing windows")
    for window, choices in (("hand-trap w k=0", ("used", "passed")), ("hand-trap w k=1", ("used", "passed")),
                            ("hand-trap w k=2-3", ("used", "passed")), ("hand-trap w k=4-7", ("used", "passed")),
                            ("hand-trap w k=8+", ("used", "passed")), ("own main phase", ("play", "set", "end")),
                            ("battle window", ("attack", "no attack")),
                            ("opp-chain w (chain 0)", ("activate", "pass")),
                            ("opp-chain w (chain 1)", ("activate", "pass")),
                            ("opp-chain w (chain 2)", ("activate", "pass")),
                            ("own-chain window", ("activate", "pass"))):  # fmt: skip
        va_table(humans, window, choices)
        for seat in (0, 1):
            pass
        va_by_seat(humans, window, choices)
    section("SEC2b the same gaps by v bin (test 4) and on LP-0 games (test 5)")
    for window, choices in (("hand-trap w k=1", ("used", "passed")), ("hand-trap w k=2-3", ("used", "passed")),
                            ("own main phase", ("play", "end")), ("battle window", ("attack", "no attack")),
                            ("opp-chain w (chain 0)", ("activate", "pass")), ("own-chain window", ("activate", "pass"))):  # fmt: skip
        print(f"  -- {window}")
        va_by_vbin(humans, window, choices)
        va_table([g for g in humans if not g["sur"]], window, choices, "(LP-0 games only)")
    section("SEC2c VA gaps by bot arm (ladder)")
    for lab in arms_in_order(bots):
        cells = []
        for window, choices in (("hand-trap w k=1", ("used", "passed")),
                                ("hand-trap w k=2-3", ("used", "passed")),
                                ("opp-chain w (chain 0)", ("activate", "pass")),
                                ("own main phase", ("play", "end")),
                                ("battle window", ("attack", "no attack")),
                                ("own-chain window", ("activate", "pass"))):  # fmt: skip
            rows = [[(g["gid"], w[2]) for g in bots[lab] for w in g["windows"]
                     if w[0] == window and w[1] == ch and w[2] is not None] for ch in choices]  # fmt: skip
            if min(len(r) for r in rows) < 30:
                cells.append(f"{window.split()[0]}:n<30")
                continue
            gap, se = diff_stats(rows[0], rows[1])
            cells.append(f"{window.split()[0]} {gap:+.3f}+-{se:.3f}")
        print(f"  {lab:8s} " + " | ".join(cells), flush=True)

    # ---- SEC3: turn-level VA
    section("SEC3 turn-level VA: v at my first decision of the turn -> v at the next turn (my view)")
    for kind in ("ended with plays left", "played out (no early end)", "plays, no idle choice",
                 "no play available"):
        for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
            for tb in ("T1", "T2", "T3-4", "T5-6", "T7+"):
                rows = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                        if tr["kind"] == kind and tbucket(tr["turn"]) == tb and tr["va"] is not None]
                n, m, se = stats(rows)
                if n >= 50:
                    print(f"  {lab:6s} {kind:22s} {tb:5s} {m:+.3f}+-{se:.3f} n={n}", flush=True)
    section("SEC3b ended-with-plays-left minus played-out, inside v-at-turn-start bins (test 4); by seat; "
            "LP-0 games (test 5)")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        allv = sorted(tr["v0"] for g in games for tr in g["turns"] if tr["va"] is not None)
        if not allv:
            continue
        edges = [allv[int(len(allv) * i / 5)] for i in range(1, 5)]
        parts = []
        for b in range(5):
            a1 = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                  if tr["kind"] == "ended with plays left" and tr["va"] is not None
                  and sum(tr["v0"] > e for e in edges) == b]  # fmt: skip
            a0 = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                  if tr["kind"] == "played out (no early end)" and tr["va"] is not None
                  and sum(tr["v0"] > e for e in edges) == b]  # fmt: skip
            if len(a1) >= 50 and len(a0) >= 50:
                d, se = diff_stats(a1, a0)
                parts.append(f"vbin{b} {d:+.3f}+-{se:.3f} n={len(a1)}/{len(a0)}")
        print(f"  {lab:6s} early - played out: " + " | ".join(parts), flush=True)
        for tag, sel in (("seat0", lambda g, tr: tr["seat"] == 0), ("seat1", lambda g, tr: tr["seat"] == 1),
                         ("LP-0", lambda g, tr: not g["sur"]), ("surrender", lambda g, tr: g["sur"]),
                         ("half0", lambda g, tr: g["half"] == 0), ("half1", lambda g, tr: g["half"] == 1)):
            a1 = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                  if tr["kind"] == "ended with plays left" and tr["va"] is not None and sel(g, tr)]  # fmt: skip
            a0 = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                  if tr["kind"] == "played out (no early end)" and tr["va"] is not None and sel(g, tr)]  # fmt: skip
            if len(a1) >= 50 and len(a0) >= 50:
                d, se = diff_stats(a1, a0)
                print(f"  {lab:6s} early - played out {tag:10s} {d:+.3f}+-{se:.3f} n={len(a1)}/{len(a0)}",
                      flush=True)
        # honest version: same plays already made (and same v bin), early end vs continuing to spend more
        for tag, sel in (("all", lambda g, tr: True), ("seat0", lambda g, tr: tr["seat"] == 0),
                         ("seat1", lambda g, tr: tr["seat"] == 1), ("LP-0", lambda g, tr: not g["sur"]),
                         ("half0", lambda g, tr: g["half"] == 0), ("half1", lambda g, tr: g["half"] == 1)):
            ua, ub = defaultdict(list), defaultdict(list)
            for g in games:
                for tr in g["turns"]:
                    if tr["va"] is None or not sel(g, tr):
                        continue
                    vb = sum(tr["v0"] > e for e in edges)
                    if tr["kind"] == "ended with plays left" and tr["plays_at_end"] is not None:
                        ua[(tr["plays_at_end"], vb)].append((g["gid"], tr["va"]))
                    elif tr["kind"] == "played out (no early end)":
                        for p in range(min(tr["plays"], 4)):
                            ub[(p, vb)].append((g["gid"], tr["va"]))
            d, se, n, cellrows = matched(ua, ub)
            print(f"  {lab:6s} {tag:5s} early(at p plays) - played out(turned p+ plays), matched: "
                  f"{d:+.3f}+-{se:.3f} (n={n})", flush=True)
            if tag == "all":
                for k, na, nb, ma, mb, dd in cellrows:
                    print(f"  {lab:6s}   p={k[0]} vbin{k[1]} early {ma:+.3f} n={na} continued {mb:+.3f} "
                          f"n={nb} diff {dd:+.3f}", flush=True)
    section("SEC3c per-side mean turn VA, paired within game")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"], "half": g["half"]}
                for g in games}
        per = {}
        for g in games:
            val = []
            for s in (0, 1):
                vs = [tr["va"] for tr in g["turns"] if tr["seat"] == s and tr["va"] is not None]
                val.append(sum(vs) / len(vs) if len(vs) >= 2 else None)
            per[g["gid"]] = tuple(val)
        print("   " + fmt_pair("mean turn VA", paired(per, meta, +1)), flush=True)

    # ---- SEC4: interrupt effect
    section("SEC4 interrupt effect: opponent plays after the window, used vs passed, matched on k bucket x turn "
            "x seat (and on v quintile in the *vbin* lines)")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        edges = v_edges([w["v"] for g in games for w in g["intr"]])
        for hand_only in (True, False):
            cells = int_cells(games, hand_only)
            d, se, N, rows = matched({k: c["used"] for k, c in cells.items()},
                                     {k: c["passed"] for k, c in cells.items()})
            for key, nu, np_, mu, mp, dd in rows:
                print(f"  {lab:6s} {'hand' if hand_only else 'any ':4s} k={key[0]:3s} {key[1]:5s} seat{key[2]} "
                      f"used {mu:5.2f} n={nu:5d} passed {mp:5.2f} n={np_:5d} diff {dd:+.2f}", flush=True)
            print(f"  {lab:6s} {'hand' if hand_only else 'any ':4s} MATCHED k x turn x seat "
                  f"{d:+.3f} +- {se:.3f} (n={N})", flush=True)
            cells = int_cells(games, hand_only, edges)
            d, se, N, _ = matched({k: c["used"] for k, c in cells.items()},
                                  {k: c["passed"] for k, c in cells.items()}, min_cell=10)
            print(f"  {lab:6s} {'hand' if hand_only else 'any ':4s} MATCHED + v quintile  "
                  f"{d:+.3f} +- {se:.3f} (n={N})", flush=True)
            if not hand_only:
                # per-side version (tests 1/2): plays prevented by this side's interrupts, from the cell means
                meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"],
                                   "half": g["half"]} for g in games}  # fmt: skip
                for tag, ed in (("k x turn x seat", None), ("+ v quintile", edges)):
                    cs = int_cells(games, False, ed)
                    cmean = {k: sum(x for _, x in c["passed"]) / len(c["passed"])
                             for k, c in cs.items() if c["passed"]}  # fmt: skip
                    per = {}
                    for g in games:
                        val = []
                        for s in (0, 1):
                            xs = []
                            for w in g["intr"]:
                                if w["seat"] != s or not w["used"]:
                                    continue
                                vb = sum(w["v"] > e for e in ed) if ed else 0
                                mp = cmean.get((bucket(w["k"]), tbucket(w["turn"]), w["seat"], vb))
                                if mp is not None:
                                    xs.append(mp - w["rest"])
                            val.append(sum(xs) / len(xs) if xs else None)
                        per[g["gid"]] = tuple(val)
                    print(f"   interrupt effect ({tag}): " + fmt_pair(
                        "plays prevented/used window", paired(per, meta, +1)), flush=True)

    # ---- SEC5: card economy
    section("SEC5 card economy per own turn: board adds (summon/spsummon/mset/sset), hand/extra activations, "
            "cards fetched (deck/grave/banished), opponent LP damage")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"], "half": g["half"]}
                for g in games}
        for name, key, direction in (("board adds/turn", "adds", +1), ("hand spends/turn", "spent", -1),
                                     ("cards fetched/turn", "fetched", +1), ("damage/turn", "dmg", +1)):
            per = {}
            for g in games:
                val = []
                for s in (0, 1):
                    ts = [tr for tr in g["turns"] if tr["seat"] == s]
                    val.append(sum(tr[key] for tr in ts) / len(ts) if ts else None)
                per[g["gid"]] = tuple(val)
            print(f"   {lab:6s} " + fmt_pair(name, paired(per, meta, direction)), flush=True)
    section("SEC5b turn VA by board adds / plays / cards spent per turn (humans and bots)")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        for key, cap in (("adds", 2), ("plays", 3), ("spent", 2), ("dmg", 2)):
            cells = []
            for a_ in range(cap + 1):
                rows = [(g["gid"], tr["va"]) for g in games for tr in g["turns"]
                        if tr["va"] is not None and min(tr[key], cap) == a_]
                n, m, se = stats(rows)
                if n >= 50:
                    cells.append(f"{key}={a_ if a_ < cap else str(cap) + '+'} {m:+.3f}+-{se:.3f} n={n}")
            if cells:
                print(f"  {lab:6s} " + " | ".join(cells), flush=True)

    # ---- SEC6: critic agreement (conc logs)
    if conc:
        section("SEC6 critic agreement (tw40 vs x0040 games, v and P(opponent concedes this turn) on every decision)")
        pairs = [(x, v) for g in conc for v, x in g["pairs"]]
        if len(pairs) < 100:
            print("  ALERT: too few same-turn (v, x) pairs", flush=True)
        else:
            xs = [p[0] for p in pairs]
            vs = [p[1] for p in pairs]
            mx, mv = sum(xs) / len(xs), sum(vs) / len(vs)
            cov = sum((x - mx) * (v - mv) for x, v in pairs) / len(pairs)
            sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / len(pairs))
            sv = math.sqrt(sum((v - mv) ** 2 for v in vs) / len(pairs))
            agree = sum((x > 0) == (v > 0) for x, v in pairs if x != 0 and v != 0)
            nn = sum(1 for x, v in pairs if x != 0 and v != 0)
            print(f"  same-turn consecutive pairs n={len(pairs)}: corr(dv, dx) {cov / (sx * sv):+.3f}; "
                  f"sign agreement {agree / nn:.1%} of {nn}", flush=True)
        # turn-level: does the concession critic reward the turns the human value rewards?
        pair = [(tr["dv_turn"], tr["dx_turn"]) for g in conc for tr in g["turns"]
                if tr["dv_turn"] is not None and tr["dx_turn"] is not None]  # fmt: skip
        if len(pair) >= 100:
            dv = [p[0] for p in pair]
            dx = [p[1] for p in pair]
            mdv, mdx = sum(dv) / len(dv), sum(dx) / len(dx)
            cov = sum((a - mdv) * (b - mdx) for a, b in pair) / len(pair)
            sa = math.sqrt(sum((a - mdv) ** 2 for a in dv) / len(pair))
            sb = math.sqrt(sum((b - mdx) ** 2 for b in dx) / len(pair))
            nz = [(a, b) for a, b in pair if a != 0 and b != 0]
            print(f"  turn level (my first -> last decision of a turn) n={len(pair)}: corr(dv,dx) "
                  f"{cov / (sa * sb):+.3f}, sign agreement "
                  f"{sum((a > 0) == (b > 0) for a, b in nz) / len(nz):.1%} of {len(nz)}", flush=True)
            for key in ("dv_turn", "dx_turn"):
                for kind in ("ended with plays left", "played out (no early end)"):
                    rows = [(g["gid"], tr[key]) for g in conc for tr in g["turns"]
                            if tr["kind"] == kind and tr[key] is not None]
                    n, m, se = stats(rows)
                    if n >= 100:
                        print(f"  {key:8s} {kind:28s} {m:+.3f}+-{se:.3f} n={n}", flush=True)
            for bucket_ in (0, 1, 2):
                for key in ("dv_turn", "dx_turn"):
                    rows = [(g["gid"], tr[key]) for g in conc for tr in g["turns"]
                            if tr[key] is not None and min(tr["dmg"] // 1000, 2) == bucket_]
                    n, m, se = stats(rows)
                    if n >= 100:
                        print(f"  {key:8s} damage {bucket_ if bucket_ < 2 else '2'}000+ "
                              f"{m:+.3f}+-{se:.3f} n={n}", flush=True)
        # per window choice: VA under each critic
        for window, choices in (("hand-trap w k=0", ("used", "passed")), ("hand-trap w k=1", ("used", "passed")),
                                ("hand-trap w k=2-3", ("used", "passed")),
                                ("opp-chain w (chain 0)", ("activate", "pass")),
                                ("own main phase", ("play", "set", "end")),
                                ("battle window", ("attack", "no attack")),
                                ("own-chain window", ("activate", "pass"))):  # fmt: skip
            parts = []
            for ch in choices:
                rows_v = [(g["gid"], w[2]) for g in conc for w in g["windows"]
                          if w[0] == window and w[1] == ch and w[2] is not None]  # fmt: skip
                rows_x = [(g["gid"], w[3]) for g in conc for w in g["windows"]
                          if w[0] == window and w[1] == ch and w[3] is not None]  # fmt: skip
                n, m, se = stats(rows_v)
                nx, mx_, sex = stats(rows_x)
                if n >= 50 and nx >= 50:
                    parts.append(f"{ch} v {m:+.3f}+-{se:.3f} x {mx_:+.3f}+-{sex:.3f} (n={n}/{nx})")
            if parts:
                print(f"  {window:24s} " + " | ".join(parts), flush=True)
        # pilots side by side: same deals, so this is test 3 for every metric in one place
        section("SEC6b tw40 vs x0040 on the same deals (x0040 wins 62.1%: the stronger pilot)")
        for name, key, direction in (("board adds/turn", "adds", +1), ("hand spends/turn", "spent", -1),
                                     ("damage/turn", "dmg", +1)):
            by_p = defaultdict(list)
            for g in conc:
                for s in (0, 1):
                    ts = [tr for tr in g["turns"] if tr["seat"] == s]
                    if ts:
                        by_p[g["pil"][s]].append((g["gid"], sum(tr[key] for tr in ts) / len(ts)))
            a_, b_ = by_p.get("tw40", []), by_p.get("x0040", [])
            if a_ and b_:
                d, se = diff_stats(a_, b_)
                print(f"  {name:18s} tw40 {sum(x for _, x in a_) / len(a_):+.3f} "
                      f"x0040 {sum(x for _, x in b_) / len(b_):+.3f} diff(tw40-x0040) {d:+.3f}+-{se:.3f}", flush=True)
        # rate metrics by pilot
        for name, (num, den, direction) in RATES.items():
            by_p = defaultdict(list)
            for g in conc:
                for s in (0, 1):
                    c = g["counter"][s]
                    if c.get(den, 0) >= 2:
                        by_p[g["pil"][s]].append((g["gid"], c.get(num, 0) / c[den]))
            a_, b_ = by_p.get("tw40", []), by_p.get("x0040", [])
            if len(a_) >= 30 and len(b_) >= 30:
                d, se = diff_stats(a_, b_)
                print(f"  {name:36s} tw40 {sum(x for _, x in a_) / len(a_):6.1%} n={len(a_)} | "
                      f"x0040 {sum(x for _, x in b_) / len(b_):6.1%} n={len(b_)} | diff {d:+.3f}+-{se:.3f}", flush=True)
        # per-side turn VA and interrupt effect by pilot
        for metric in ("turn VA", "interrupt effect"):
            by_p = defaultdict(list)
            for g in conc:
                if metric == "turn VA":
                    for s in (0, 1):
                        vs = [tr["va"] for tr in g["turns"] if tr["seat"] == s and tr["va"] is not None]
                        if vs:
                            by_p[g["pil"][s]].append((g["gid"], sum(vs) / len(vs)))
                else:
                    # prevented plays: matched within the game's own windows would need the population
                    # baseline; use rest plays after a used window minus after a passed window per side
                    for s in (0, 1):
                        u = [w["rest"] for w in g["intr"] if w["seat"] == s and w["used"]]
                        p = [w["rest"] for w in g["intr"] if w["seat"] == s and not w["used"]]
                        if len(u) >= 2 and len(p) >= 2:
                            by_p[g["pil"][s]].append((g["gid"], sum(u) / len(u) - sum(p) / len(p)))
            a_, b_ = by_p.get("tw40", []), by_p.get("x0040", [])
            if len(a_) >= 30 and len(b_) >= 30:
                d, se = diff_stats(a_, b_)
                print(f"  {metric:36s} tw40 {sum(x for _, x in a_) / len(a_):+.3f} n={len(a_)} | "
                      f"x0040 {sum(x for _, x in b_) / len(b_):+.3f} n={len(b_)} | diff {d:+.3f}+-{se:.3f}", flush=True)

    # ---- SEC7: stratified behaviour-vs-winning (test 4 for rate metrics)
    section("SEC7 behaviour and winning within matched strata (window, seat, turn bucket, v quintile): "
            "difference in how often the eventual winner took it")
    for window, actions in (("hand-trap w k=0", ("used",)), ("hand-trap w k=1", ("used",)),
                            ("hand-trap w k=2-3", ("used",)), ("hand-trap w k=4-7", ("used",)),
                            ("opp-chain w (chain 0)", ("activate",)), ("own main phase", ("play",)),
                            ("own main phase", ("end",)), ("battle window", ("attack",)),
                            ("own-chain window", ("activate",))):  # fmt: skip
        for action in actions:
            for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
                allv = sorted(w[6] for g in games for w in g["windows"] if w[0] == window)
                if len(allv) < 500:
                    continue
                edges = [allv[int(len(allv) * i / 5)] for i in range(1, 5)]
                rows = []
                for g in games:
                    for w in g["windows"]:
                        if w[0] != window:
                            continue
                        vb = sum(w[6] > e for e in edges)
                        rows.append((g["gid"], (vb, w[4], tbucket(w[5])),
                                     g["winner"] == w[4], float(w[1] == action)))  # fmt: skip
                # strat() takes (game, stratum, won, a): a = took the action
                t, se, n = strat(rows)
                a1 = sum(1 for _g, _s, y, a in rows if a and y)
                a0 = sum(1 for _g, _s, y, a in rows if a and not y)
                if n >= 200:
                    print(f"  {lab:6s} {window:24s} {action:8s} winners-minus-losers {t:+.3f} +- {se:.3f} "
                          f"(n={n}, winners took it {a1}, losers {a0})", flush=True)

    # ---- SEC8: VA per card spent / per play (interaction efficiency)
    section("SEC8 VA per play made and per card spent, per side and per turn (interaction efficiency)")
    for lab, games in (("humans", humans), ("bots", [g for lab in bots for g in bots[lab]])):
        meta = {g["gid"]: {"first": g["first"], "winner": g["winner"], "sur": g["sur"], "half": g["half"]}
                for g in games}
        for name, expr in (("plays/turn", lambda tr: tr["plays"]),
                           ("VA per play", lambda tr: tr["va"] / tr["plays"] if tr["va"] is not None and
                            tr["plays"] else None),
                           ("VA per card spent", lambda tr: tr["va"] / tr["spent"] if tr["va"] is not None and
                            tr["spent"] else None)):  # fmt: skip
            per = {}
            for g in games:
                val = []
                for s in (0, 1):
                    xs = [expr(tr) for tr in g["turns"] if tr["seat"] == s and expr(tr) is not None]
                    val.append(sum(xs) / len(xs) if xs else None)
                per[g["gid"]] = tuple(val)
            print(f"   {lab:6s} " + fmt_pair(name, paired(per, meta, +1)), flush=True)

    # ---- SEC9: the passing metrics, one row per arm on the same decks
    section("SEC9 ladder: the metrics that passed, one row per arm (same 21 decks, opps=4, seed 0, human value)")
    cols = ["games", "N2 prevented/window", "N2 paired win", "opp-chain VA gap", "opp-chain conditioned",
            "hand-trap k=1 gap", "hand-trap k=2-3 gap", "cards fetched/turn", "damage/turn",
            "board adds/turn", "N1 early-vs-continue"]  # fmt: skip
    table = {lab: arm_metrics(bots[lab]) for lab in arms_in_order(bots)}
    print("  " + f"{'arm':8s} " + " ".join(f"{c:22.22s}" for c in cols), flush=True)
    for lab, row in table.items():
        print("  " + f"{lab:8s} " + " ".join(f"{row.get(c, '-'):22s}" for c in cols), flush=True)
    for lab, row in table.items():
        for k, v in row.items():
            if v not in ("-", "") and ("nan" in v.lower() or "inf" in v.lower()):
                print(f"ALERT play_metrics: {lab} {k} = {v}", flush=True)
                return 3

    print("\nDONE play_metrics", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
