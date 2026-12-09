"""Start, watch and steer DeepSeek agents on the opencode v2 service (decklight.infra.ocagents).

  scripts/dev/oca.py start <name> <brief.md> [--model M] [--dir D]
  scripts/dev/oca.py say <name> "<text>" [--queue]     # steer now (next step) or queue after the turn
  scripts/dev/oca.py status                            # every agent: busy/idle, tokens, last update
  scripts/dev/oca.py tail <name> [-n 10] [--think]     # recent tool calls / text
  scripts/dev/oca.py stop <name>
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from decklight.infra import ocagents as oc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("name"); s.add_argument("brief", type=Path)
    s.add_argument("--model", default=oc.DEFAULT_MODEL); s.add_argument("--dir", type=Path, default=oc.ROOT)
    s = sub.add_parser("say"); s.add_argument("name"); s.add_argument("text"); s.add_argument("--queue", action="store_true")
    sub.add_parser("status")
    s = sub.add_parser("tail"); s.add_argument("name"); s.add_argument("-n", type=int, default=10)
    s.add_argument("--think", action="store_true"); s.add_argument("-w", type=int, default=300)
    s = sub.add_parser("stop"); s.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "start":
        if not a.brief.exists():
            raise SystemExit(f"brief {a.brief} not found. action: write it first")
        print(a.name, oc.start(a.name, a.brief, a.model, a.dir), flush=True)
    elif a.cmd == "say":
        oc.say(a.name, a.text, "queue" if a.queue else "steer"); print("sent", flush=True)
    elif a.cmd == "status":
        for name, r in oc._load().items():
            i = oc.info(name)
            print(f"{name:12} {'BUSY' if i['busy'] else 'idle':4} {i['outcome'] or '':10} in {i['in']} out {i['out']} "
                  f"cache {i['cache_read']} upd {i['updated']}  brief {r['brief']}", flush=True)
    elif a.cmd == "tail":
        print("\n".join(oc.tail(a.name, a.n, a.w, a.think)), flush=True)
    elif a.cmd == "stop":
        oc.interrupt(a.name); print("interrupted", flush=True)


if __name__ == "__main__":
    main()
