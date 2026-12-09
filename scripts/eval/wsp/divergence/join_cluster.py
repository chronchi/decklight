#!/usr/bin/env python3
"""Join the tw40 and H22k policy logs of the same human MyCard decisions, then cluster where they diverge.

Inputs: `runs/wsp-divergence/logs/{tw40,h22k}/sel600.jsonl.gz` from the internal behaviour log (`--value V
--policy CKPT` (identical games, so decisions join 1:1: assert picks and options match).
Value added (VA) is the internal value-added audit's definition: next decision's v from the same side minus this v,
the last decision of an LP-0 game scored against the result, a surrender game's last decision dropped.
Bot VA uses the same rule on tw40's own games (`runs/paired-t2-20261120-0646/behaviour/s*/tw40.jsonl.gz`).

Three kinds of evidence per cluster:
  human VA by action kind   mean VA of human decisions in the same (window, k) where the human picked that kind
                            (turn <= 8, the range the value is calibrated on); only separates when the kinds differ
  human VA by side          on the divergent decisions only: VA when the human picked tw40's option vs H22k's option
                            (always separates, but which humans choose which is not random -- an upper bound)
  bot VA by kind            VA of tw40's own picks in its bot games, same (window, k, kind)

Writes under runs/wsp-divergence/work/:
  decisions.tsv.gz    one row per human decision: both policies' argmax/p_max, contexts, k, VA, divergence
  clusters.txt        per (window, k): divergence rate, top swaps, human side VA, bot VA of the cell
  cells.txt           action cells (window, k, tw40 kind -> H22k kind) with the three evidences
  bot_context.tsv.gz  bot decisions with context, kind and VA

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/join_cluster.py
Exit 3 on empty input / unaligned games / no divergences.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

CHAIN, IDLE, BATTLE, SELECT_CARD, SELECT_UNSELECT = 0x10, 0xB, 0xA, 0xF, 0x1A
HAND = 0x2
PLAYS = {"activate", "summon", "spsummon"}
KNAMES = ["k=0", "k=1", "k=2-3", "k=4-7", "k8+"]
V_LO, V_HI = -0.3, 0.3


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


def vbin(v: float) -> str:
    return "v<=-0.3" if v <= V_LO else "-0.3<v<0.3" if v < V_HI else "v>=0.3"


def value_added(g: dict, vfield: int = 9) -> list[float | None]:
    d = g["decisions"]
    lp0 = g["end_lp"][1 - g["winner"]] <= 0
    out = []
    for i, x in enumerate(d):
        if i + 1 < len(d):
            nx = d[i + 1]
            out.append((nx[vfield] if nx[0] == x[0] else -nx[vfield]) - x[vfield])
        else:
            out.append(((1.0 if x[0] == g["winner"] else -1.0) - x[vfield]) if lp0 else None)
    return out


def contexts(g: dict) -> list[dict]:
    """Per decision: window, k (the turn player's plays this turn before it), option kinds, counts."""
    seen: Counter = Counter()
    rows = []
    for x in g["decisions"]:
        seat, turn, msg, pick, tp, phase, chain, lp, opts = x[:9]
        picked = opts[pick] if pick < len(opts) else ("?", 0, 0)
        rows.append({
            "seat": seat, "turn": turn, "msg": msg, "phase": phase, "chain": chain, "k": seen[(turn, tp)],
            "n_opts": len(opts), "n_hand": sum(1 for o in opts if o[2] == HAND),
            "n_field": sum(1 for o in opts if o[2] not in (0, HAND)),
            "window": window(msg, seat, tp, opts), "own": seat == tp,
            "kind": picked[0], "code": picked[1], "lp": lp,  # fmt: skip
        })
        if seat == tp and picked[0] in PLAYS:
            seen[(turn, tp)] += 1
    return rows


def stats(rows: list[tuple[str, float]]) -> tuple[int, float, float]:
    """n, mean, game-clustered SE over (game, x)."""
    n = len(rows)
    if n < 2:
        return n, float("nan"), float("nan")
    m = sum(x for _, x in rows) / n
    by: dict[str, float] = defaultdict(float)
    for gid, x in rows:
        by[gid] += x - m
    return n, m, math.sqrt(sum(s * s for s in by.values())) / n


def diff(a: tuple, b: tuple) -> tuple[float, float]:
    """difference of two (n, mean, se) cells and its SE (independent games)."""
    return a[1] - b[1], math.sqrt(a[2] ** 2 + b[2] ** 2)


def fmt(n: int, m: float, se: float) -> str:
    return "n    0   nan" if n == 0 else f"n {n:5d} {m:+.4f} +- {se:.4f}"


def load_bot(paths: list[Path]) -> list[tuple]:
    out = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                g = json.loads(line)
                if not g["decisions"]:
                    continue
                if len(g["decisions"][0]) < 10:
                    raise SystemExit(f"ALERT {p} has no v: bot logs must be scored by the human value")
                for x, c, v in zip(g["decisions"], contexts(g), value_added(g), strict=True):
                    if v is not None and c["turn"] <= 8:
                        out.append((g["file"], c, v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tw40", type=Path, default=Path("runs/wsp-divergence/logs/tw40/sel600.jsonl.gz"))
    ap.add_argument("--h22k", type=Path, default=Path("runs/wsp-divergence/logs/h22k/sel600.jsonl.gz"))
    ap.add_argument("--bot-glob", default="runs/paired-t2-20261120-0646/behaviour/s*/tw40.jsonl.gz")
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work"))
    ap.add_argument("--max-turn", type=int, default=8, help="turns the human value is calibrated on")
    ap.add_argument("--min-cell", type=int, default=25, help="cells printed in cells.txt need this many divergences")
    ap.add_argument("--va-logs", type=Path, default=Path("runs/va-20261117/logs"),
                    help="human value logs of human_va.tsv: v is joined from here when the policy logs have none")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    def read(p: Path) -> dict[str, dict]:
        games = {}
        with gzip.open(p, "rt") as f:
            for line in f:
                g = json.loads(line)
                games[g["file"]] = g
        return games

    T, H = read(a.tw40), read(a.h22k)
    if not T or not H:
        raise SystemExit("ALERT empty logs")
    vneed = any(x[9] is None for g in T.values() for x in g["decisions"][:1])
    vmap: dict[str, dict] = {}
    if vneed:  # policy_two.py: no value head loaded, join v from the human value's own logs
        for gz in sorted(a.va_logs.glob("*.jsonl.gz")):
            with gzip.open(gz, "rt") as f:
                for line in f:
                    g = json.loads(line)
                    vmap[g["file"]] = {"n": len(g["decisions"]), "pick": tuple(x[3] for x in g["decisions"]),
                                       "sig": sum(hash(str(x[8])) for x in g["decisions"]),
                                       "v": [x[9] for x in g["decisions"]]}
        if not vmap:
            raise SystemExit(f"ALERT policy logs carry no v and {a.va_logs} has no logs")
        print(f"joining v from {a.va_logs}: {len(vmap)} games", flush=True)
    if set(T) != set(H):
        raise SystemExit(f"ALERT games differ: {len(T)} tw40 vs {len(H)} h22k, {len(set(T) ^ set(H))} exclusive")

    ndiv = 0
    rows_out = []
    cl: dict[tuple, Counter] = defaultdict(Counter)
    clva: dict[tuple, list] = defaultdict(list)          # (window,k,side) -> [(game, VA)] on divergences
    cellva: dict[tuple, list] = defaultdict(list)        # (window,k,tw kind,h kind,side) -> [(game, VA)]
    cells: dict[tuple, Counter] = defaultdict(Counter)
    agree = Counter()
    for gid in sorted(T):
        gt, gh = T[gid], H[gid]
        ct = contexts(gt)
        if len(gt["decisions"]) != len(gh["decisions"]):
            raise SystemExit(f"ALERT {gid}: {len(gt['decisions'])} vs {len(gh['decisions'])} decisions")
        for xt, xh in zip(gt["decisions"], gh["decisions"], strict=True):
            if xt[3] != xh[3] or xt[8] != xh[8]:
                raise SystemExit(f"ALERT {gid}: picks/options differ between the runs (not the same games)")
        if vneed:
            vm = vmap.get(gid)
            if vm is None:
                raise SystemExit(f"ALERT {gid} not in {a.va_logs}: cannot join v")
            if vm["n"] != len(gt["decisions"]) or vm["pick"] != tuple(
                    x[3] for x in gt["decisions"]) or vm["sig"] != sum(hash(str(x[8])) for x in gt["decisions"]):
                raise SystemExit(f"ALERT {gid}: decisions in {a.va_logs} differ from the policy log; v join is wrong")
            gt = {**gt, "decisions": [x[:9] + [v] + list(x[10:]) for x, v in zip(gt["decisions"], vm["v"],
                                                                                  strict=True)]}  # fmt: skip
        vat = value_added(gt)
        for i, (xt, xh, c, va) in enumerate(zip(gt["decisions"], gh["decisions"], ct, vat, strict=True)):
            pick, opts, v = xt[3], xt[8], xt[9]
            pt, ph = xt[11], xh[11]
            kind_t = opts[pt][0] if pt < len(opts) else "?"
            kind_h = opts[ph][0] if ph < len(opts) else "?"
            d = pt != ph
            ndiv += d
            key = (c["window"], kbucket(c["k"]))
            cl[key]["n"] += 1
            cl[key]["div"] += d
            if d:
                cl[key][f"swap {kind_t}->{kind_h}"] += 1
                side = "tw40" if pick == pt else "h22k" if pick == ph else "neither"
                cl[key][f"hum sides {side}"] += 1
            agree["total"] += 1
            agree["tw40"] += pick == pt
            agree["h22k"] += pick == ph
            if va is not None and c["turn"] <= a.max_turn:
                if d:
                    side = "tw40" if pick == pt else "h22k" if pick == ph else "neither"
                    clva[key + (side,)].append((gid, va))
                    cellva[key + (kind_t, kind_h, side)].append((gid, va))
                    cells[key + (kind_t, kind_h)]["n_div"] += 1
            rows_out.append(
                [gid, i, c["seat"], c["turn"], c["msg"], c["phase"], c["chain"], c["k"],
                 c["n_opts"], c["n_hand"], c["n_field"], c["window"], key[1], len(gt["decisions"]),
                 gt["first"], gt["winner"], round(v, 4), "" if va is None else round(va, 4),
                 pick, c["kind"], kind_t, kind_h, pt, ph, xt[10], xh[10], xt[12], xh[12], int(d),
                 int(pick == pt), int(pick == ph), vbin(v)]  # fmt: skip
            )
    if not ndiv:
        raise SystemExit("ALERT no divergence between the two policies")

    hdr = ["game", "idx", "seat", "turn", "msg", "phase", "chain", "k", "n_opts", "n_hand", "n_field", "window",
           "kb", "n_dec", "first", "winner", "v", "va", "pick", "kind_hum", "kind_tw", "kind_h", "arg_tw", "arg_h",
           "p_tw", "p_h", "pm_tw", "pm_h", "div", "hum_eq_tw", "hum_eq_h", "vbin"]  # fmt: skip
    with gzip.open(a.out / "decisions.tsv.gz", "wt") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows_out:
            f.write("\t".join(str(x) for x in r) + "\n")

    bot = load_bot(sorted(Path().glob(a.bot_glob)))
    if not bot:
        raise SystemExit(f"ALERT no bot games matched {a.bot_glob}")
    bkind: dict[tuple, list] = defaultdict(list)
    bcell: dict[tuple, list] = defaultdict(list)
    with gzip.open(a.out / "bot_context.tsv.gz", "wt") as f:
        f.write("game\twindow\tkb\tkind\tcode\tturn\tk\tva\n")
        for gid, c, va in bot:
            kb = kbucket(c["k"])
            bkind[(c["window"], kb, c["kind"])].append((gid, va))
            bcell[(c["window"], kb)].append((gid, va))
            f.write(f"{gid}\t{c['window']}\t{kb}\t{c['kind']}\t{c['code']}\t{c['turn']}\t{c['k']}\t{va:+.4f}\n")
    nb = len({b[0] for b in bot})

    pm_t = sum(float(r[26]) for r in rows_out) / len(rows_out)
    pm_h = sum(float(r[27]) for r in rows_out) / len(rows_out)
    with (a.out / "clusters.txt").open("w") as f:
        f.write(f"games {len(T)}  decisions {len(rows_out)}  tw40 != H22k {ndiv} "
                f"({100 * ndiv / len(rows_out):.1f}%)\n")
        f.write(f"human agreement: tw40 {100 * agree['tw40'] / agree['total']:.1f}%  "
                f"h22k {100 * agree['h22k'] / agree['total']:.1f}%  (mean p_max tw40 {pm_t:.3f} "
                f"h22k {pm_h:.3f})\n")
        f.write(f"bot: {nb} tw40 games, {len(bot)} scored decisions\n")
        f.write(f"columns: n, div (rate); human VA (turns<=8) of divergences where the human picked tw40's / "
                f"H22k's / neither option; bot VA of every pick in the cell\n")
        for key in sorted(cl, key=lambda k: -cl[k]["div"]):
            c = cl[key]
            if not c["div"]:
                continue
            f.write(f"\n{key[0]:10s} {key[1]:6s} n {c['n']:6d} div {c['div']:5d} ({100 * c['div'] / c['n']:.1f}%)"
                    f"  hum: tw40 {c['hum sides tw40']} / h22k {c['hum sides h22k']} / neither "
                    f"{c['hum sides neither']}\n")  # fmt: skip
            if c["div"] >= a.min_cell:
                for side in ("tw40", "h22k", "neither"):
                    n, m, se = stats(clva[key + (side,)])
                    f.write(f"  human VA | human picked {side:7s} {fmt(n, m, se)}\n")
                n, m, se = stats(bcell.get(key, []))
                f.write(f"  bot VA   | all tw40 picks      {fmt(n, m, se)}\n")
            swaps = sorted((k[5:], v) for k, v in c.items() if k.startswith("swap ") and v)
            f.write("  swaps " + ", ".join(f"{k}: {v}" for k, v in swaps[:6]) + "\n")

    with (a.out / "cells.txt").open("w") as f:
        f.write(f"# action cells, turns<=8: {nb} tw40 bot games, {len(bot)} bot decisions\n")
        f.write("# human VA by kind = all human decisions in the same (window,k) picking that kind; "
                "human VA | side = divergent decisions only\n")
        for ck in sorted(cells, key=lambda k: -cells[k]["n_div"]):
            w, kb, a_t, a_h = ck
            if cells[ck]["n_div"] < a.min_cell:
                continue
            f.write(f"\n{w:10s} {kb:6s} {a_t:8s} -> {a_h:8s} n_div {cells[ck]['n_div']}\n")
            if a_t == a_h:
                f.write("  (same option kind: the divergence is which card/target -- compare the side rows)\n")
            else:
                for kind, name in ((a_t, "tw40 kind"), (a_h, "H22k kind")):
                    n, m, se = stats(bkind.get((w, kb, kind), []))
                    f.write(f"  bot VA   [{name:9s}] {fmt(n, m, se)}\n")
                d, se = diff(stats(bkind.get((w, kb, a_t), [])), stats(bkind.get((w, kb, a_h), [])))
                f.write(f"  dVA_bot  {d:+.4f} +- {se:.4f}\n")
            for side in ("tw40", "h22k", "neither"):
                n, m, se = stats(cellva.get(ck + (side,), []))
                f.write(f"  human VA | human picked {side:7s} {fmt(n, m, se)}\n")
            if a_t != a_h:
                d, se = diff(stats(cellva.get(ck + ("tw40",), [])), stats(cellva.get(ck + ("h22k",), [])))
                f.write(f"  dVA_human|side {d:+.4f} +- {se:.4f}\n")
    print(f"wrote {a.out}/decisions.tsv.gz ({len(rows_out)} rows), clusters.txt, cells.txt, bot_context.tsv.gz",
          flush=True)
    print(f"divergences {ndiv}; human agrees with tw40 {100 * agree['tw40'] / agree['total']:.1f}%, "
          f"with H22k {100 * agree['h22k'] / agree['total']:.1f}%", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
