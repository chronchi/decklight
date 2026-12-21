# Fixtures

- `*-getrooms.json`: scrubbed copies of `data/cache/online-rooms/*-getrooms.json`, captured 2026-12-11 with
  read-only `GET /api/getrooms` (§3, §13 G1). Scrubbing replaces every `users[].name` with `p<N>` (N = the entry's
  array index in that room) and every `roomnotes` with `""` (empty) or `note<N>` (N = the room's array index).
  Every other value and every JSON type is verbatim: `roomid` a number, `istart` a string, `needpass`, `no_check`
  and `no_shuffle` booleans, `duel_flag` a 64-bit number, `users[] {pos, name}`. The raw captures stay in `runs/`,
  not git. `asia-getrooms.json` is the empty list (`{"rooms":[]}`).
- `config/app/lflists/0TCG.lflist.conf` at the repository root: verbatim copy of
  `data/cache/lflists/0TCG.lflist.conf`, EDOPro's "2026.10 TCG" list. Its
  hash is asserted to be `390338427`: the value measured on 2026-12-11 (71 of 87 EU rooms used it, plan §3) and
  the value an independent Python port of `gframe/deck_manager.cpp:80` computes over this file.

Regenerate the JSON fixtures with:

```python
import json, pathlib
src = pathlib.Path('data/cache/online-rooms')
dst = pathlib.Path('rust/crates/decklight-rooms/tests/fixtures')
for name in ['eu-comp-getrooms.json', 'eu-casual-getrooms.json', 'us-casual-getrooms.json',
             'us-comp-getrooms.json', 'asia-getrooms.json']:
    d = json.loads((src / name).read_text(encoding='utf-8'))
    for i, room in enumerate(d.get('rooms', [])):
        room['roomnotes'] = '' if room['roomnotes'] == '' else f'note{i}'
        for j, user in enumerate(room['users']):
            user['name'] = f'p{j}'
    (dst / name).write_text(json.dumps(d, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
```
