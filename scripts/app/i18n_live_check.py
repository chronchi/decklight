"""i18n gate on live frames: every `{msg, args}` in a `ws_transcript.py` dump renders to its English `text`.

    uv run python scripts/app/i18n_live_check.py data/cache/app/x/py.jsonl.gz data/cache/app/x/rs.jsonl.gz

Renders with the client runtime (`web/lib/i18n.js` under node; card names from the card DB) and lists the
object paths that carry a `text` with no `msg` (English a client cannot translate). Exits 2 on any mismatch.
"""

from __future__ import annotations

import collections
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "unit"), str(ROOT / "scripts" / "app")]

import test_i18n_py_parity as parity  # noqa: E402
import transcript_compare as tc  # noqa: E402


def bare_paths(value, path: str, out: collections.Counter) -> None:
    if isinstance(value, dict):
        if isinstance(value.get("text"), str) and "msg" not in value:
            out[re.sub(r"\[\d+\]", "[]", path)] += 1
        for k, v in value.items():
            bare_paths(v, f"{path}.{k}", out)
    elif isinstance(value, list):
        for v in value:
            bare_paths(v, path + "[]", out)


def main(paths: list[str]) -> int:
    bad_total = 0
    for name in paths:
        found: list = []
        bare: collections.Counter = collections.Counter()
        for i, rec in enumerate(tc.load(pathlib.Path(name))):
            parity._walk(rec["frame"], found, f"#{i}")
            bare_paths(rec["frame"], "$", bare)
        rendered = parity._render([(m, a) for m, a, _t, _p in found], names="auto")
        bad = [(p, m, t, r) for (m, _a, t, p), r in zip(found, rendered) if t is not None and t != r]
        keys = {m for m, *_ in found}
        print(f"{name}: {len(found)} messages, {len(keys)} keys, {len(bad)} mismatches")
        for b in bad[:10]:
            print("  mismatch", b)
        print("  text without msg:", bare.most_common(12))
        bad_total += len(bad)
    if bad_total:
        print(f"ALERT i18n_live_check: {bad_total} mismatches", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
