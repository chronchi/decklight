"""Read decisive search overrides in full: true board and both hands, options with card texts, the search's candidates
and per-sample scores, the pick vs the choice, and the context keys.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/overrides/show_override.py \
        --games runs/full-r1-20261030-1609/full_r1 --decisions runs/wsp-overrides/full-r1/decisions.tsv.gz \
        --filter "decisive=1" --n 5
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import decklight

decklight.__path__.append(str(ROOT.parent / "ygo-zero/src/decklight"))

from scripts.eval.wsp.overrides.analyse import HAND, PHASE, cell_of, load_games, opts_of  # noqa: E402
from decklight.analysis.events import deck_path  # noqa: E402
from decklight.decks import load_ydk  # noqa: E402
from decklight.demos.names import CardNames  # noqa: E402
from decklight.engine.cpp_env import CppEnv  # noqa: E402
from decklight.engine.duel import DuelConfig, Engine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--filter", default="decisive=1", help="comma key=value over decisions.tsv columns")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--sort", default="z")
    ap.add_argument("--deck-dir", type=Path, default=None)
    a = ap.parse_args()
    rows = []
    with gzip.open(a.decisions, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            rows.append(dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True)))
    for kv in [x for x in a.filter.split(",") if x]:
        k, v = kv.split("=", 1)
        rows = [r for r in rows if r.get(k) == v]
    if not rows:
        print("ALERT show_override: no rows match", flush=True)
        return 3
    key = (lambda r: float(r.get(a.sort) or 0)) if a.sort in ("z", "gap") else (lambda r: r.get(a.sort, ""))
    rows.sort(key=key, reverse=True)
    picked, used_games = [], set()
    for r in rows:  # spread over games first
        if r["game"] in used_games:
            continue
        picked.append(r)
        used_games.add(r["game"])
        if len(picked) >= a.n:
            break
    for r in rows:
        if len(picked) >= a.n:
            break
        if r not in picked:
            picked.append(r)
    recs = {str(g.get("game_idx")): g for g in load_games(a.games) if g.get("search")}
    nn = CardNames().names
    texts = {}
    try:
        from decklight.cards.embed import card_texts

        texts = {c: (nm, t) for c, (nm, t) in card_texts().items()}
    except Exception:  # noqa: BLE001
        pass
    engine = Engine()
    for r in picked[: a.n]:
        rec = recs.get(r["game"])
        if rec is None:
            print(f"ALERT show_override: game {r['game']} not found", flush=True)
            return 3
        deck = (lambda n: load_ydk(a.deck_dir / f"{n}.ydk")) if a.deck_dir else (lambda n: load_ydk(deck_path(n)))
        env = CppEnv(engine, DuelConfig(deck(rec["decks"][0]), deck(rec["decks"][1]), seed=int(rec["seed"])),
                     rec.get("auto_single", True))  # fmt: skip
        obs, k = env.reset(), int(r["k"])
        for i in range(k):
            obs = env.step(int(rec["choices"][i]))
        o = opts_of(obs)
        g = obs["global"]
        seat, tw = int(env.player), int(rec["s_seat"])
        first = seat if int(g[4]) else 1 - seat
        tp = seat if int(g[5]) else 1 - seat
        e = next(e for e in rec["search"] if int(e["k"]) == k)
        ch, pl = int(e["chosen"]), int(e["played"])
        ci, pi = e["cands"].index(ch), e["cands"].index(pl)
        print(f"\n=== game {r['game']} decision {k} | turn {int(g[2])} phase {PHASE.get(int(g[3]), int(g[3]))} "
              f"chain {int(g[20])} | seats: first {first}, S(deck {rec['decks'][tw]}) is seat {tw} ({'first' if tw == first else 'second'})",
              flush=True)  # fmt: skip
        print(f"  context: {cell_of(r)}  (k_plays {r['k_plays']}, window {r['window']}, dir "
              f"{r['picked_kind']}->{r['chosen_kind']}, gap {r['gap']}, z {r['z']})", flush=True)
        cards = env.cards()
        for p in (0, 1):
            for loc, nm in ((2, "hand"), (3, "M"), (4, "S"), (5, "GY")):
                cs = [int(c) for c, pp, ll in zip(cards["code"], cards["player"], cards["location"])
                      if pp == p and ll == loc]  # fmt: skip
                if cs:
                    print(f"  seat{p} {nm}: {[nn.get(c, str(c)) for c in cs]}", flush=True)
        print("  options:", flush=True)
        for i, (kind, code, loc) in enumerate(o):
            nm = nn.get(code, str(code))
            tag = ""
            if i == int(rec["choices"][k]):
                tag += " [recorded]"
            if i == ch:
                tag += " [SEARCH CHOSEN]"
            if i == pl:
                tag += " [policy pick]"
            print(f"   {i:2d} {kind:9s} {nm} loc {loc}{tag}", flush=True)
        print(f"  cands {e['cands']}  chosen {ch} (mean {e['scores'][ci]:.4f})  played {pl} "
              f"(mean {e['scores'][pi]:.4f})", flush=True)
        print(f"  samples chosen {[round(float(x), 3) for x in e['samples'][ci]]}", flush=True)
        print(f"  samples played {[round(float(x), 3) for x in e['samples'][pi]]}", flush=True)
        for i in (pl, ch):
            nm, txt = texts.get(o[i][1], ("", ""))
            if txt:
                print(f"  text[{i}] {nm}: {txt[:240]}", flush=True)
        print("  next:", end=" ", flush=True)
        nxt = []
        try:
            for j in range(k + 1, min(k + 7, len(rec["choices"]))):
                ao = opts_of(obs)
                nxt.append(f"{int(rec['actors'][j])}:{ao[int(rec['choices'][j])][0] if int(rec['choices'][j]) < len(ao) else '?'}")
                obs = env.step(int(rec["choices"][j]))
                if obs is None:
                    break
        except (IndexError, RuntimeError):
            nxt.append("(replay desync after the decision)")
        print(" ".join(nxt), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
