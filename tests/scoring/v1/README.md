# Scoring v1 fixtures

- `supplied-values.json` contains hand-calculated synthetic value changes, turn-two levels and an unequal-arm clustered SE. The unequal arms are two games with twenty zero-valued A observations each and one B observation each (0 and 1).
- `bot-substeps.json` is the Python projection of the tracked random-bot replay `tests/fixtures/records2/engine-Branded-BlueEyes-9003.json.gz`. Both seats are tagged bot. There are 310 responses, 115 multi-option scoring rows, 196 forced steps and 114 valid adjacent pairs. Response 73 has two successive legal lists and responses 74 and 75 are forced. The fixture uses the recorded C++ core and rules. It contains the row projection and legal masks.

Regenerate the Python projection from the repository root.

```sh
uv run python - <<'PY'
import gzip
import json
from decklight.mycard.stream_replay import replay_scoring_rows

with gzip.open("tests/fixtures/records2/engine-Branded-BlueEyes-9003.json.gz", "rt") as source:
    evidence = replay_scoring_rows(json.load(source))
print(json.dumps(evidence, separators=(",", ":")))
PY
```

Compare the projection with `uv run pytest -q tests/unit/test_public_scoring.py` and the Rust C++ replay with `cargo test -p decklight-analysis --test scoring` from `rust/`. The latter checks the full projection and the fixture's compound and forced sequence.
