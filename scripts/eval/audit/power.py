#!/usr/bin/env python3
"""Phase 0 measurement contract: minimum detectable effects (MDE) for the estimators the model card uses.

Two estimators (plan v2 §3 Power, X2):
  paired binary   a win/loss pair per deal (candidate vs control on the same deal); the test is McNemar, and the
                  MDE is a function of n and the two discordant cells p10 = P(candidate wins, control loses),
                  p01 = P(candidate loses, control wins) -- never of the marginal win rate.
  clustered       any VA / rate endpoint with a game- or archetype-clustered SE (play_metrics.py, g1 population).

    PYTHONPATH=src .venv/bin/python scripts/eval/audit/power.py --table
    PYTHONPATH=src .venv/bin/python scripts/eval/audit/power.py --from-g1 runs/starts-gate-20261128-1600/sg/g1_s2.population.json
    PYTHONPATH=src .venv/bin/python scripts/eval/audit/power.py --from-run runs/starts-gate-20261128-1600/sg/g1_s2
    PYTHONPATH=src .venv/bin/python scripts/eval/audit/power.py --table --from-g1 ... --json runs/model-card-20261129/power.json

Formulas (two-sided alpha, power 1-beta):
  k        = z(1 - alpha/2) + z(power)
  binary   MDE = k * sqrt( (p10 + p01)/n - (p10 - p01)^2 / n )        [the McNemar SE of the paired difference]
  clustered MDE = k * se
`paired_binary_mde` and `clustered_mde` are the functions model_card.py imports. Exit 3 only on an impossible input
(non-finite, n < 2, a cell outside [0, 1], p10 + p01 > 1, a negative SE).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# the plan's paired-binary row (plan v2 §3 Power), used only as a self-check of the formula
PLAN_TABLE = {744: 6.1, 1488: 4.3, 3000: 3.0, 6000: 2.1, 12000: 1.5}
TABLE_N = (744, 1488, 3000, 6000, 12000)
TABLE_DISCORDANCE = (0.30, 0.35)

BINARY_FORMULA = "mde = (z(1-alpha/2) + z(power)) * sqrt((p10 + p01)/n - (p10 - p01)^2/n)"
CLUSTERED_FORMULA = "mde = (z(1-alpha/2) + z(power)) * se"


class Impossible(ValueError):
    """An input that cannot produce an MDE (NaN, n < 2, a probability outside [0, 1])."""


def _finite(x, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as e:
        raise Impossible(f"{name} is not a number: {x!r}") from e
    if not math.isfinite(v):
        raise Impossible(f"{name} is not finite: {v}")
    return v


def k_factor(alpha: float = 0.05, power: float = 0.80) -> float:
    """k = z(1 - alpha/2) + z(power) for a two-sided test."""
    a, p = _finite(alpha, "alpha"), _finite(power, "power")
    if not 0 < a < 1 or not 0 < p < 1:
        raise Impossible(f"alpha/power outside (0, 1): {a}, {p}")
    return statistics.NormalDist().inv_cdf(1 - a / 2) + statistics.NormalDist().inv_cdf(p)


def paired_binary_mde(n, p10, p01, alpha: float = 0.05, power: float = 0.80) -> dict:
    """MDE of a paired binary endpoint from n pairs and the two discordant cells (both as shares of n)."""
    n = _finite(n, "n")
    if n < 2 or n != int(n):
        raise Impossible(f"n must be an integer >= 2, got {n!r}")
    n = int(n)
    p10, p01 = _finite(p10, "p10"), _finite(p01, "p01")
    for name, x in (("p10", p10), ("p01", p01)):
        if not 0 <= x <= 1:
            raise Impossible(f"{name} outside [0, 1]: {x}")
    if p10 + p01 > 1 + 1e-12:
        raise Impossible(f"p10 + p01 = {p10 + p01:.6f} > 1: not discordant-cell shares")
    k = k_factor(alpha, power)
    var = (p10 + p01) / n - (p10 - p01) ** 2 / n
    if var < 0:  # cannot happen for valid cells; kept so a bad float never yields a NaN silently
        raise Impossible(f"negative variance {var}")
    mde = k * math.sqrt(var)
    return {
        "estimator": "paired binary (McNemar)",
        "n": n,
        "p10": p10,
        "p01": p01,
        "discordance": p10 + p01,
        "effect": p10 - p01,
        "se": math.sqrt(var),
        "mde": mde,
        "mde_pp": 100 * mde,
        "alpha": alpha,
        "power": power,
        "k": k,
        "formula": BINARY_FORMULA,
    }


def clustered_mde(se, alpha: float = 0.05, power: float = 0.80) -> dict:
    """MDE of any endpoint given its (game- or archetype-)clustered standard error."""
    se = _finite(se, "se")
    if se < 0:
        raise Impossible(f"se < 0: {se}")
    k = k_factor(alpha, power)
    return {
        "estimator": "clustered",
        "se": se,
        "mde": k * se,
        "mde_pp": 100 * k * se,
        "alpha": alpha,
        "power": power,
        "k": k,
        "formula": CLUSTERED_FORMULA,
    }


# ---------------------------------------------------------------- readers


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise Impossible(f"cannot read {path}: {e}") from e


def from_g1(path: Path) -> dict:
    """The G1-population MDEs: the prereg-fixed weighted (archetype-clustered) and the unweighted estimator."""
    d = read_json(path)
    out: dict = {"input": str(path), "results": {}}
    for label, block in (("weighted (archetype-clustered, prereg-fixed)", d.get("population")),
                         ("unweighted (sensitivity analysis)", d.get("unweighted"))):
        if not isinstance(block, dict) or "se_cluster" not in block:
            raise Impossible(f"{path}: no {label.split()[0]} block with se_cluster")
        res = clustered_mde(block["se_cluster"])
        res.update({k: block.get(k) for k in ("n_pairs", "n_archetypes", "win_a", "win_b", "diff", "z_cluster",
                                              "effective_pairs") if k in block})
        out["results"][label] = res
    pop = d.get("population") or {}
    unw = d.get("unweighted") or {}
    if isinstance(pop.get("n_pairs"), int) and isinstance(unw.get("n_pairs"), int):
        out["paired_binary_from_marginals"] = (
            "not derived: the marginal win rates and clustered SE do not identify p10/p01; "
            "use --from-run on the unit rows for the McNemar MDE"
        )
    return out


def _starts_pairs(files: list[Path]) -> dict | None:
    """Pair `start` + `arm` + `learner_win` rows (starts-gate units) into deals with two arms."""
    pairs: dict = {}
    rows = 0
    for f in files:
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                return None
            if not isinstance(r, dict) or not {"start", "arm", "learner_win"} <= set(r):
                return None
            rows += 1
            key = (r.get("kind"), r["start"])
            seen = pairs.setdefault(key, {})
            if r["arm"] in seen and seen[r["arm"]] != r["learner_win"]:
                return None  # the same deal twice with different outcomes: not a paired design, do not average
            seen[r["arm"]] = r["learner_win"]
    if not rows:
        return None
    both = {k: v for k, v in pairs.items() if isinstance(v, dict) and "a" in v and "b" in v}
    extra = sorted(a for v in pairs.values() for a in v if a not in ("a", "b"))
    if not both or extra:
        return None
    return {"format": "starts units (start + arm a/b + learner_win)", "pairs": both, "rows": rows,
            "files": len(files), "unpaired": len(pairs) - len(both)}


def _gauntlet_pairs(files: list[Path]) -> dict | None:
    """Pair `a_win` rows of two arms on the same deal: key (matchup suffix, deck_a, deck_b, seed, a_first)."""
    needed = {"a_win", "matchup", "deck_a", "deck_b", "seed", "a_first"}
    rows: dict = {}
    n = 0
    for f in files:
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                return None
            if not isinstance(r, dict) or not needed <= set(r):
                return None
            n += 1
            tag = str(r["matchup"])
            arm, _, suffix = tag.rpartition("-")
            if not arm:
                return None
            key = (suffix, r["deck_a"], r["deck_b"], int(r["seed"]), bool(r["a_first"]))
            seen = rows.setdefault(key, {})
            if arm in seen and seen[arm] != float(r["a_win"]):
                return None  # same deal twice with different outcomes: ambiguous, never averaged
            seen[arm] = float(r["a_win"])
    if not n:
        return None
    paired = {k: v for k, v in rows.items() if len(v) == 2}
    if not paired:
        return None
    return {"format": "gauntlet games.jsonl (a_win per arm on the same deal)", "pairs": paired, "rows": n,
            "files": len(files), "unpaired": len(rows) - len(paired)}


def from_run(run: Path) -> dict:
    """MDE of a run's paired games if it has two arms on the same deal; else an explicit `not measured`."""
    if not run.exists():
        return {"input": str(run), "measured": False, "reason": f"{run} does not exist"}
    files = [run] if run.is_file() else sorted(p for p in run.rglob("*.jsonl")
                                               if p.is_file() and p.stat().st_size < 50_000_000)[:400]
    if not files:
        return {"input": str(run), "measured": False, "reason": "no *.jsonl under the run"}
    found = None
    for reader in (_starts_pairs, _gauntlet_pairs):
        found = reader(files)
        if found:
            break
    if not found:
        head = files[0]
        first = next((ln for ln in head.read_text().splitlines() if ln.strip()), "")
        try:
            keys = sorted(json.loads(first).keys())[:12]
        except json.JSONDecodeError:
            keys = []
        return {"input": str(run), "measured": False,
                "reason": f"no recognised paired-game rows (first file {head.name} keys {keys}); "
                          f"want start+arm+learner_win or a_win+matchup+deck_a+deck_b+seed+a_first"}
    pairs = found["pairs"]
    arms = sorted({a for v in pairs.values() for a in v})
    n = len(pairs)
    p10 = sum(1 for v in pairs.values() if v["a"] == 1 and v["b"] == 0) / n
    p01 = sum(1 for v in pairs.values() if v["a"] == 0 and v["b"] == 1) / n
    wa = sum(v["a"] for v in pairs.values()) / n
    wb = sum(v["b"] for v in pairs.values()) / n
    res = paired_binary_mde(n, p10, p01)
    res.update({"arm_a": "a" if "a" in arms else arms[0], "arm_b": "b" if "b" in arms else arms[1],
                "wr_a": wa, "wr_b": wb, "diff": wa - wb})
    return {"input": str(run), "measured": True, "format": found["format"], "rows": found["rows"],
            "files": found["files"], "unpaired_deals": found["unpaired"], "result": res}


# ---------------------------------------------------------------- output


def table() -> dict:
    """The generic paired-binary table: equal discordant cells at 0.30 and 0.35."""
    rows = []
    for n in TABLE_N:
        row = {"n": n, "columns": {}}
        for pd in TABLE_DISCORDANCE:
            res = paired_binary_mde(n, pd / 2, pd / 2)
            row["columns"][f"{pd:.2f}"] = {"mde_pp": res["mde_pp"], "se": res["se"]}
        rows.append(row)
    check = {f"{n}": {"computed_pp": round(r["columns"]["0.35"]["mde_pp"], 3), "plan_pp": PLAN_TABLE[n]}
             for n, r in ((r["n"], r) for r in rows)}
    worst = max(abs(v["computed_pp"] - v["plan_pp"]) for v in check.values())
    payload = {
        "estimator": "paired binary (McNemar), equal discordant cells p10 = p01 = discordance/2",
        "alpha": 0.05, "power": 0.80, "sides": 2,
        "k": k_factor(), "formula": BINARY_FORMULA,
        "rows": rows, "plan_check": check, "plan_check_max_abs_deviation_pp": worst,
    }
    print(f"paired-binary MDE, two-sided alpha .05, power .80 (k = {k_factor():.4f}); equal cells p10 = p01")
    print(f"  {'n':>7s}  " + "  ".join(f"disc {d:.2f}" for d in TABLE_DISCORDANCE))
    for r in rows:
        cells = "  ".join(f"{r['columns'][f'{d:.2f}']['mde_pp']:8.2f} pp" for d in TABLE_DISCORDANCE)
        print(f"  {r['n']:7d}  {cells}")
    print(f"  plan v2 §3 Power quotes ~6.1 / 4.3 / 3.0 / 2.1 / 1.5 pp at discordance 0.35 "
          f"(max |deviation| {worst:.3f} pp)", flush=True)
    return payload


def print_g1(payload: dict) -> None:
    print(f"\nG1-population MDEs from {payload['input']}")
    for label, res in payload["results"].items():
        print(f"  {label:48s} se {res['se']:.5f} -> MDE {res['mde_pp']:.2f} pp "
              f"(diff {100 * (res.get('diff') or 0):+.2f} pp, z {res.get('z_cluster') or float('nan'):+.2f}, "
              f"n {res.get('n_pairs')})", flush=True)
    print(f"  {payload['paired_binary_from_marginals']}", flush=True)


def print_run(payload: dict) -> None:
    print(f"\nrun {payload['input']}")
    if not payload["measured"]:
        print(f"  not measured: {payload['reason']}", flush=True)
        return
    r = payload["result"]
    print(f"  format: {payload['format']}")
    print(f"  {r['n']} deals, {payload['files']} files, {payload['unpaired_deals']} unpaired rows ignored; "
          f"{r['arm_a']} wr {r['wr_a']:.4f} vs {r['arm_b']} wr {r['wr_b']:.4f} (diff {100 * r['diff']:+.2f} pp)")
    print(f"  p10 {r['p10']:.4f}, p01 {r['p01']:.4f}, discordance {r['discordance']:.4f} -> "
          f"SE {r['se']:.5f}, MDE {r['mde_pp']:.2f} pp; observed |effect| {abs(100 * r['effect']):.2f} pp, "
          f"z {r['effect'] / r['se'] if r['se'] else float('nan'):+.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", action="store_true", help="generic paired-binary table (744..12,000)")
    ap.add_argument("--from-g1", type=Path, metavar="PATH",
                    help="g1_s2.population.json: weighted and unweighted clustered MDEs")
    ap.add_argument("--from-run", type=Path, metavar="RUN",
                    help="a run with paired game rows (two arms on the same deal); else 'not measured'")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--json", type=Path, help="write every section above here as JSON")
    a = ap.parse_args()
    if not (a.table or a.from_g1 or a.from_run):
        ap.error("nothing to do: pass --table, --from-g1 PATH or --from-run RUN")

    payload: dict = {"alpha": a.alpha, "power": a.power, "k": k_factor(a.alpha, a.power)}
    try:
        if a.table:
            payload["table"] = table()
        if a.from_g1:
            payload["g1"] = from_g1(a.from_g1)
            print_g1(payload["g1"])
        if a.from_run:
            payload["run"] = from_run(a.from_run)
            print_run(payload["run"])
    except Impossible as e:
        print(f"ALERT power: impossible input: {e}", flush=True)
        return 3
    # re-check every MDE this run produced: a NaN here would poison the model card silently
    for bad in _walk_mde(payload):
        print(f"ALERT power: non-finite MDE at {bad}", flush=True)
        return 3
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"\nwrote {a.json}", flush=True)
    return 0


def _walk_mde(node, path="") -> list[str]:
    """Paths to any non-finite MDE in the payload (fail fast rather than report a NaN)."""
    bad: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else str(k)
            if k == "mde" and isinstance(v, float) and not math.isfinite(v):
                bad.append(p)
            bad += _walk_mde(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            bad += _walk_mde(v, f"{path}[{i}]")
    return bad


if __name__ == "__main__":
    sys.exit(main())
