#!/usr/bin/env python3
# wsp 2026-11-21: does an honest world hold the opponent's true face-down card? usage: facedown_leak.py mask|nomask
# (30 GA positions from runs/wsp-search-20261120-1848; engine only, laptop-safe; run from the repo root)
"""Face-down leak, measured on the field: in accepted honest worlds, does the opponent's face-down card at the same
(location, sequence) carry the true code? Chance = share of that code among the opponent's hidden codes."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, "src")
from decklight.decks import load_ydk
from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig, Engine
from decklight.engine import constants as C
from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice, _is_public
MODE = sys.argv[1]  # nomask | mask | public
MASK = MODE != "nomask"
eng = Engine()
def facedown(env, opp, seen=None):
    t = env.cards(); out = {}
    for i in range(len(t["code"])):
        if int(t["player"][i]) == opp and int(t["location"][i]) in (C.LOCATION_SZONE, C.LOCATION_MZONE) \
           and not _is_public(int(t["location"][i]), int(t["position"][i]), bool(t["is_public"][i])) \
           and (seen is None or int(t["cardid"][i]) not in seen):
            out[(int(t["location"][i]), int(t["sequence"][i]))] = int(t["code"][i])
    return out
items = []
for f in sorted(Path("runs/wsp-search-20261120-1848/wsp/ga").glob("games-*.jsonl")):
    for l in f.read_text().splitlines():
        r = json.loads(l); items += [(r, int(e["k"])) for e in r.get("search", []) if int(e["turn"]) >= 3]
random.Random(1).shuffle(items)
same = n = 0; chance = 0.0; kchance = 0.0; pos = acc = props = 0
for rec, k in items:
    if pos >= 30: break
    names, me = rec["decks"], int(rec["s_seat"]); opp = 1 - me
    cfg = DuelConfig(load_ydk(f"decks/gauntlet/{names[0]}.ydk"), load_ydk(f"decks/gauntlet/{names[1]}.ydk"), seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True); obs = env.reset(); tr = SeenTracker(me); tr.update(env); keys = []
    for c in rec["choices"][:k]:
        keys.append(key_rank_of_choice(obs, int(c))); obs = env.step(int(c)); tr.update(env)
    true_fd = facedown(env, opp, tr.seen)
    true_fd = {p: c for p, c in true_fd.items()}
    if not true_fd: continue
    det = Determinizer(eng, cfg, True, me, rec["choices"][:k], tr.seen, obs, random.Random(k), prefix_keys=keys,
                       tries=64, keep_env=True, mask_hidden_opp=MASK, public_replay=MODE == "public")
    hid_codes = [det.cur[opp][s]["code"] for s in det._hidden_slots(opp)]
    pos += 1
    for _ in range(8):
        g = det.sample(); props += 1
        if g is None: continue
        acc += 1
        wfd = facedown(g[2], opp)
        for p, c in true_fd.items():
            if p in wfd:
                n += 1; same += wfd[p] == c; chance += hid_codes.count(c) / len(hid_codes)
                kk = [h for h in hid_codes if det._code_kind(h) == det._code_kind(c)]
                kchance += kk.count(c) / len(kk)
print(f"mode {MODE}: positions {pos}, worlds {acc}/{props}; face-down cards on the field: world==true {same}/{n} = "
      f"{same / max(n, 1):.3f} (chance {chance / max(n, 1):.3f}, same-kind chance {kchance / max(n, 1):.3f})", flush=True)
