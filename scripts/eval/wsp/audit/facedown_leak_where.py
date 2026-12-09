#!/usr/bin/env python3
# wsp 2026-11-21: swap one face-down opponent card in the true config and report which replayed step rejects it.
import json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, "src")
from decklight.decks import load_ydk
from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig, Engine
from decklight.engine import constants as C
from decklight.search import determinize as D
eng = Engine()
items = []
for f in sorted(Path("runs/wsp-search-20261120-1848/wsp/ga").glob("games-*.jsonl")):
    for l in f.read_text().splitlines():
        r = json.loads(l); items += [(r, int(e["k"])) for e in r.get("search", []) if int(e["turn"]) >= 3]
random.Random(1).shuffle(items)
fails = Counter(); pos = 0
for rec, k in items:
    if pos >= 30: break
    names, me = rec["decks"], int(rec["s_seat"]); opp = 1 - me
    cfg = DuelConfig(load_ydk(f"decks/gauntlet/{names[0]}.ydk"), load_ydk(f"decks/gauntlet/{names[1]}.ydk"), seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True); obs = env.reset(); tr = D.SeenTracker(me); tr.update(env); keys = []; steps = []
    for c in rec["choices"][:k]:
        keys.append(D.key_rank_of_choice(obs, int(c))); steps.append((int(env.player), obs)); obs = env.step(int(c)); tr.update(env)
    det = D.Determinizer(eng, cfg, True, me, rec["choices"][:k], tr.seen, obs, random.Random(k), prefix_keys=keys, tries=8, mask_hidden_opp=True)
    base = det.base[opp]
    fd = [s for s in det._hidden_slots(opp) if det.cur[opp][s]["location"] == C.LOCATION_SZONE]
    others = [s for s in det._hidden_slots(opp) if det.cur[opp][s]["location"] == C.LOCATION_DECK]
    if not fd or not others: continue
    pos += 1
    s0 = fd[0]
    # swap the face-down card's code with a spell/trap code from a hidden deck slot of a different code
    cand = [s for s in others if det._code_kind(det.cur[opp][s]["code"]) == "spell" and det.cur[opp][s]["code"] != det.cur[opp][s0]["code"]]
    if not cand: continue
    s1 = cand[0]
    mains = {0: list(det.true_main[0]), 1: list(det.true_main[1])}
    mains[opp][s0], mains[opp][s1] = mains[opp][s1], mains[opp][s0]
    world = det._build_config(mains)
    e2 = CppEnv(eng, world, True)
    o = e2.reset(); bad = None
    for i, (key, rank) in enumerate(det.prefix_keys):
        idx = D.find_by_key_rank(o, key, rank)
        if idx is None:
            a, ob = steps[i]
            bad = ("opp" if a == opp else "me", int(key[0]), int(key[5]), "WILD" if key[1] == D.WILD else "exact", i, len(det.prefix_keys)); break
        o = e2.step(idx)
    if bad is None:
        ok = D.root_obs_equal(o, obs)
        bad = ("root_ok" if ok else "root_mismatch",)
        if not ok:
            diff = [kk for kk in obs if kk != "priv_code" and not (hasattr(obs[kk], "shape") and hasattr(o[kk], "shape") and obs[kk].shape == o[kk].shape and (obs[kk] == o[kk]).all())]
            bad = ("root_mismatch",) + tuple(diff[:3])
    fails[bad[:4]] += 1
print(fails.most_common(15))
