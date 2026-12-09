#!/usr/bin/env python3
# wsp 2026-11-21: after public replay, which face-down positions still hold the true code, and does `me`'s own root
# obs name that code (obs_history / known_code)? Engine only, laptop-safe; run from the repo root.
import json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from decklight.decks import load_ydk
from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig, Engine
from decklight.engine import constants as C
from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice, _is_public
eng = Engine()
def facedown(env, opp, seen=None):
    t = env.cards(); out = {}
    for i in range(len(t["code"])):
        if int(t["player"][i]) == opp and int(t["location"][i]) in (C.LOCATION_SZONE, C.LOCATION_MZONE) \
           and not _is_public(int(t["location"][i]), int(t["position"][i]), bool(t["is_public"][i])) \
           and (seen is None or int(t["cardid"][i]) not in seen):
            out[(int(t["location"][i]), int(t["sequence"][i]))] = (int(t["code"][i]), int(t["cardid"][i]))
    return out
items = []
for f in sorted(Path("runs/wsp-search-20261120-1848/wsp/ga").glob("games-*.jsonl")):
    for l in f.read_text().splitlines():
        r = json.loads(l); items += [(r, int(e["k"])) for e in r.get("search", []) if int(e["turn"]) >= 3]
random.Random(1).shuffle(items)
pos = 0; rows = []
for rec, k in items:
    if pos >= 30: break
    names, me = rec["decks"], int(rec["s_seat"]); opp = 1 - me
    cfg = DuelConfig(load_ydk(f"decks/gauntlet/{names[0]}.ydk"), load_ydk(f"decks/gauntlet/{names[1]}.ydk"), seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True); obs = env.reset(); tr = SeenTracker(me); tr.update(env); keys = []
    for c in rec["choices"][:k]:
        keys.append(key_rank_of_choice(obs, int(c))); obs = env.step(int(c)); tr.update(env)
    true_fd = facedown(env, opp, tr.seen)
    if not true_fd: continue
    named = set(obs["obs_history"][:, 2].tolist()) | set(obs["obs_history"][:, 3].tolist()) | set(np.asarray(obs["known_code"]).ravel().tolist())
    det = Determinizer(eng, cfg, True, me, rec["choices"][:k], tr.seen, obs, random.Random(k), prefix_keys=keys,
                       tries=64, keep_env=True, public_replay=True)
    hid = [det.cur[opp][s]["code"] for s in det._hidden_slots(opp)]
    pos += 1
    hits = Counter(); tot = Counter()
    for _ in range(8):
        g = det.sample()
        if g is None: continue
        wfd = facedown(g[2], opp)
        for p, (c, _) in true_fd.items():
            if p in wfd:
                tot[p] += 1; hits[p] += wfd[p][0] == c
    for p, (c, cid) in true_fd.items():
        if tot[p]:
            kk = [h for h in hid if det._code_kind(h) == det._code_kind(c)]
            rows.append((rec["game_idx"], k, p, c, hits[p], tot[p], kk.count(c) / len(kk), c in named,
                         det.cur[opp][cid - det.base[opp]]["location"] if 0 <= cid - det.base[opp] < len(det.true_main[opp]) else -1,
                         det.n_skipped, det.n_free))
print("game k pos code hits/tot kchance named | skipped free")
for r in rows:
    print(*r[:4], f"{r[4]}/{r[5]}", f"{r[6]:.2f}", r[7], "|", r[9], r[10])
fr = [r[4] / r[5] for r in rows]
nm = [r[4] / r[5] for r in rows if r[7]]; un = [r[4] / r[5] for r in rows if not r[7]]
print(f"positions {len(rows)}: mean hit {np.mean(fr):.3f}; named-in-obs {len(nm)} mean {np.mean(nm) if nm else float('nan'):.3f}; "
      f"not named {len(un)} mean {np.mean(un) if un else float('nan'):.3f}; kchance {np.mean([r[6] for r in rows]):.3f}")
print("always-true positions:", sum(1 for r in rows if r[4] == r[5]))
