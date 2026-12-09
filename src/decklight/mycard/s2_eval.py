"""Population weights and paired inference for the preregistered v4 S2 gate."""

import math
from collections import Counter, defaultdict


def population_weights(cells, evaluation):
    """Freeze weights from supported cells before any policy outcomes are available."""
    weights = {}
    pooled = []
    total = sum(cells.values())
    buckets = sorted({cell[1] for cell in cells})
    for bucket in buckets:
        members = sorted(cell for cell in cells if cell[1] == bucket)
        supported = [cell for cell in members if evaluation.get(cell)]
        if not supported:
            raise ValueError(f"The {bucket} bucket has no verified eval starts.")
        missing = [cell for cell in members if cell not in supported]
        uniform = {cell: cells[cell] / (total * len(evaluation[cell])) for cell in supported}
        if missing:
            target = ("other", bucket)
            if target not in uniform:
                target = min(supported, key=lambda cell: (cells[cell], cell))
            moved = sum(cells[cell] for cell in missing)
            uniform[target] += moved / (total * len(evaluation[target]))
            pooled.append({"bucket": bucket, "missing": [cell[0] for cell in missing],
                           "represented_by": target[0], "population": moved})
        for cell, weight in uniform.items():
            for start in evaluation[cell]:
                weights[start["game"]] = weight
    if not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("Eval starts have duplicate IDs or do not represent the source cells.")
    direct = total - sum(group["population"] for group in pooled)
    return weights, {"population": total, "directly_covered": direct, "pooled": pooled,
                     "effective_pairs": 1 / sum(weight**2 for weight in weights.values())}


def paired_effect(rows):
    """Summarize (a, b, weight, archetype) rows with globally centered cluster scores."""
    total = math.fsum(weight for _, _, weight, _ in rows)
    if total <= 0:
        raise ValueError("The paired analysis has no weighted starts.")
    win_a = math.fsum(a * weight for a, _, weight, _ in rows) / total
    win_b = math.fsum(b * weight for _, b, weight, _ in rows) / total
    diff = math.fsum((a - b) * weight for a, b, weight, _ in rows) / total
    clusters = defaultdict(list)
    for a, b, weight, archetype in rows:
        clusters[archetype].append((a - b - diff) * weight / total)
    counts = len(clusters)
    variance = math.fsum(math.fsum(terms)**2 for terms in clusters.values())
    se = math.sqrt(counts / (counts - 1) * variance) if counts > 1 else None
    return {"n_pairs": len(rows), "n_archetypes": counts, "win_a": win_a, "win_b": win_b, "diff": diff,
            "se_cluster": se, "z_cluster": diff / se if se and se > 1e-15 else None,
            "effective_pairs": total**2 / math.fsum(weight**2 for _, _, weight, _ in rows)}


def score_games(starts, records):
    """Require both recorded-seed results for every verified start, then score G1."""
    weights = [start["eval_weight"] for start in starts]
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights) or not math.isclose(math.fsum(weights), 1):
        raise ValueError("Expected positive frozen eval weights summing to one.")
    pairs = defaultdict(dict)
    for row in records:
        index, arm = row["start"], row["arm"]
        if (not 0 <= index < len(starts) or arm not in ("a", "b") or arm in pairs[index]
                or row["k"] != 0 or row["kind"] != "s2" or row["learner_win"] not in (0, 0.5, 1)):
            raise ValueError(f"Invalid or duplicate eval row at start {index}, arm {arm}.")
        start = starts[index]
        if row["game"] != start["game"] or row["seed"] != start["seed"] or row["learner_team"] != start["learner_team"]:
            raise ValueError(f"Result at index {index} does not match the frozen start.")
        pairs[index][arm] = row
    if not starts or len(pairs) != len(starts) or any(arms.keys() != {"a", "b"} for arms in pairs.values()):
        raise ValueError("G1 requires two eval results for every frozen start.")

    by_bucket = defaultdict(list)
    long = []
    cuts = Counter()
    for i, start in enumerate(starts):
        a, b = pairs[i]["a"], pairs[i]["b"]
        if a["board"] != b["board"]:
            raise ValueError(f"The two arms saw different initial boards for {start['game']}.")
        for row in (a, b):
            if row["end_reason"] == "cut":
                cuts[row["arm"]] += 1
        entry = (a["learner_win"], b["learner_win"], start["eval_weight"], start["archetype"])
        by_bucket[start["bucket"]].append(entry)
        if start["t1_decisions"] >= 45:
            long.append(entry)
    all_rows = [row for rows in by_bucket.values() for row in rows]
    pop, long_effect = paired_effect(all_rows), paired_effect(long)
    return {"population": pop, "long": long_effect, "cuts": dict(cuts),
            "unweighted": paired_effect([(a, b, 1, archetype) for a, b, _, archetype in all_rows]),
            "buckets": {b: paired_effect(rows) for b, rows in sorted(by_bucket.items())},
            "g1_pop_pass": pop["z_cluster"] is not None and pop["z_cluster"] >= 2,
            "g1_long_noharm_pass": long_effect["diff"] >= 0}
