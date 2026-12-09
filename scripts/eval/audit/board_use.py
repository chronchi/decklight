#!/usr/bin/env python3
"""Per-arm board use from public_policy_compare.py output: attack when able, activate in chain windows (own/opponent
turn), act vs end in main phase, agreement with the played arm.  python3 scripts/eval/audit/board_use.py compare.json"""

import collections
import json
import sys

with open(sys.argv[1]) as f:
    rows = json.load(f)["rows"]
arms = ["X", "Y", "H"]
print("decisions", len(rows), collections.Counter(r["message"] for r in rows).most_common(8))


def cat(label):
    l = label.split()[0] if label else ""
    return l


groups = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    m, ours = r["message"], r["ours"]
    opts = r["options"]
    if m == "SelectBattleCmd":
        if not any(o.startswith("attack") for o in opts):
            continue
        g = "battle step with an attack available"
        for a in arms:
            groups[g][a] += r["argmax"][a].startswith("attack")
        groups[g]["n"] += 1
    elif m == "SelectChain":
        if not any(not o.startswith("pass") for o in opts):
            continue
        g = f"chain window ({'our' if ours else 'opponent'} turn): activate instead of pass"
        for a in arms:
            groups[g][a] += not r["argmax"][a].startswith("pass")
        groups[g]["n"] += 1
    elif m == "SelectIdleCmd":
        g = "main phase: activate/summon instead of ending"
        for a in arms:
            groups[g][a] += not (
                r["argmax"][a].startswith("to_end")
                or r["argmax"][a].startswith("to_bp")
                or r["argmax"][a].startswith("to_m2")
            )
        groups[g]["n"] += 1
    elif m == "SelectEffectYn":
        g = "optional effect: yes"
        for a in arms:
            groups[g][a] += r["argmax"][a].lower().startswith(("yes", "activate"))
        groups[g]["n"] += 1
for g, c in groups.items():
    print(f"{g}: n={c['n']}  " + "  ".join(f"{a} {c[a] / c['n']:.0%}" for a in arms))
agree = {a: sum(r["argmax"][a] == r["played_label"] for r in rows) / len(rows) for a in arms}
print("agreement with what X played:", {a: f"{v:.0%}" for a, v in agree.items()})
