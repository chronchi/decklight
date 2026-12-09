"""The app's product game (`mode: product`) against `product_games`: same deal, same human choices, same moves.

Shared-engine plan step 5 gate B. The app (`decklight-server`) plays the bot in one seat; this script plays the
human seat over the WebSocket with the same splitmix64 stream `product_games --opp stream:<seed>` uses, then runs
`product_games --reality cpp --world belief-adopt --belief-stream seat` on the same deal and compares the two
`"kind": "game"` dumps with `product_games_compare.py --moves --strict`.

    uv run python scripts/app/product_app_parity.py \\
        --app-bin rust/target/release/decklight-serve --pg-bin rust/target/release/product_games \\
        --pairs blue-eyes:dark-magician --seed 202 --out data/cache/app/parity

One game per deal seed: seed S (even) plays the bot in seat 0, S+1 (odd) the bot in seat 1 (product_games' `s_seat
= g % 2`). The server's `--fixed-seed S` makes its game seeds S, S+1 in that order. `--budget 0` is the parity
setting (unbounded search); the default budget is the app's 90 s/turn.

Gate D (`--expect-refusal`): a server built without `--features belief` must answer `mode: product` with the build
instruction, never start the old search.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.app.duel_hash import SplitMix

ORT = ROOT / ".venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1"


def fail(msg: str) -> None:
    print(f"ALERT product_app_parity: {msg}", file=sys.stderr)
    raise SystemExit(2)


def deck_path(name: str) -> Path:
    p = Path(name)
    if p.is_file():
        return p
    for sub in ("pool", "gauntlet", "meta-2026-11"):
        q = ROOT / "decks" / sub / f"{name}.ydk"
        if q.is_file():
            return q
    fail(f"unknown deck {name}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def runtime_env(dump: Path, budget: float | None) -> dict[str, str]:
    env = dict(os.environ)
    env["YGO_OCGCORE_RS"] = str(ROOT / "build/rust/libocgcore_rs.so")
    env.setdefault("YGO_CAPI_RS", str(ROOT / "build/rust/libygoenv_capi_rs.so"))
    env["ORT_DYLIB_PATH"] = env.get("ORT_DYLIB_PATH", str(ORT))
    env["DECKLIGHT_PRODUCT_DUMP"] = str(dump)
    if budget is not None:
        env["DECKLIGHT_PRODUCT_BUDGET_S"] = str(budget)
    return env


class Server:
    def __init__(self, args, run_dir: Path, dump: Path, budget: float | None, seed: int) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        self.token = secrets.token_hex(16)
        self.log = (run_dir / "server.log").open("wb")
        cmd = [
            str(args.app_bin),
            "--port", str(self.port), "--token", self.token, "--root", str(ROOT),
            "--records", str(run_dir / "records"), "--pics-dir", str(run_dir / "pics"),
            "--ask-dir", str(run_dir / "ask"), "--fixed-seed", str(seed),
            "--onnx", str(args.onnx),
        ]
        if args.budget is not None:
            cmd += ["--search-budget", str(args.budget)]
        if args.s1_table:
            cmd += ["--s1-table", str(args.s1_table)]
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=runtime_env(dump, budget), stdout=subprocess.PIPE,
                                     stderr=self.log)
        t0 = time.time()
        while time.time() - t0 < 300:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    tail = (run_dir / "server.log").read_text(errors="replace")[-3000:]
                    fail(f"server exited before listening (rc={self.proc.returncode})\n{tail}")
                time.sleep(0.05)
                continue
            text = line.decode(errors="replace").strip()
            if "listening on" in text:
                self.port = int(text.rsplit(" ", 1)[1])
                break
        else:
            fail("server did not print 'listening on <port>'")
        # Keep draining stdout (a full pipe would stall the server); the lines are evidence when a run goes wrong.
        self.out = (run_dir / "server.out").open("wb")
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        for line in self.proc.stdout:
            self.out.write(line)
            self.out.flush()

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()
        self.out.close()


async def play_game(port: int, token: str, human_ydk: str, bot_ydk: str, first: str, human_seed: int,
                    practice: bool = False, undo_at: int = 0, surrender_after: int = 3) -> str:
    import websockets

    rng = SplitMix(human_seed)
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None, ping_interval=None) as ws:
        await ws.recv()  # hello
        await ws.send(json.dumps({
            "t": "new_game", "deck": {"ydk": human_ydk}, "bot_deck": {"ydk": bot_ydk},
            "first": first, "chain": "all", "mode": "product", "practice": practice,
        }))
        answered = 0
        undone = False
        since_undo = 0
        surrendered = False
        while True:
            frame = json.loads(await ws.recv())
            if os.environ.get("PRODUCT_PARITY_DEBUG"):
                p = frame.get("prompt")
                print(f"frame t={frame.get('t')} prompt={bool(p)} pid={p.get('id') if p else None} "
                      f"n={len(p.get('options') or []) if p else None} "
                      f"result={frame.get('result')} thinking={frame.get('thinking') is not None}", flush=True)
            if frame.get("thinking") is not None:
                continue
            if frame.get("t") == "error":
                return f"error: {frame.get('text') or frame.get('error') or frame}"
            if frame.get("result") is not None:
                return "ok"
            prompt = frame.get("prompt")
            if prompt is not None:
                if undo_at and not undone and answered == undo_at:
                    undone = True
                    since_undo = 0
                    await ws.send(json.dumps({"t": "undo"}))
                    continue
                if undone and not surrendered and since_undo >= surrender_after:
                    surrendered = True
                    await ws.send(json.dumps({"t": "surrender"}))
                    continue
                # A prompt id is not unique across consecutive decisions (it only bumps when the core's decision
                # sequence does), so every prompt frame is answered: the server checks the id of the *waiting*
                # prompt, exactly like the web client's one tap.
                n = len(prompt["options"])
                choice = rng.next() % n
                answered += 1
                if undone:
                    since_undo += 1
                await ws.send(json.dumps({"t": "choose", "prompt": int(prompt["id"]), "index": choice}))


def wait_game_line(dump: Path, n: int, timeout: float = 1800.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if dump.is_file():
            lines = [json.loads(x) for x in dump.read_text().splitlines() if x.strip()]
            games = [x for x in lines if x.get("kind") == "game"]
            if len(games) >= n:
                return games[n - 1]
        time.sleep(0.5)
    fail(f"{dump}: no game line {n} within {timeout:.0f}s")


def run_product_games(args, seed: int, human_seed: int, out: Path) -> None:
    cmd = [
        str(args.pg_bin), "--pairs", args.pairs, "--games", "1", "--seed", "0", "--game-offset", str(seed),
        "--opp", f"stream:{human_seed}", "--reality", "cpp", "--world", "belief-adopt",
        "--belief-stream", "seat", "--belief-timeout", str(args.belief_timeout),
        "--belief-stop-first-fail", "1", "--s1-table", str(args.s1_table),
        "--opp-deck-prior", args.opp_prior, "--onnx", str(args.onnx), "--honest", "1",
        "--k", "4", "--horizon", "1", "--samples", "4", "--rollout-temp", "1", "--batch", "300",
        "--out", str(out),
    ]
    env = runtime_env(Path("/dev/null"), 0.0)
    env.pop("DECKLIGHT_PRODUCT_DUMP", None)
    print("product_app_parity: " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    (out.parent / (out.name + ".log")).write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        fail(f"product_games failed (rc={p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-bin", default=str(ROOT / "rust/target/release/decklight-serve"))
    ap.add_argument("--pg-bin", default=str(ROOT / "rust/target/release/product_games"))
    ap.add_argument("--pairs", default="blue-eyes:dark-magician")
    ap.add_argument("--seed", type=int, default=202, help="the first deal seed (even: the bot is seat 0)")
    ap.add_argument("--games", type=int, default=2, help="2 = bot seat 0 (seed), then seat 1 (seed+1)")
    ap.add_argument("--start-at", type=int, default=0, help="1 = play only the bot-seat-1 deal (seeds restart)")
    ap.add_argument("--human-seed", type=int, default=77001, help="the human's splitmix64 seed (every game)")
    ap.add_argument("--belief-timeout", type=float, default=2.0)
    ap.add_argument("--s1-table", default=str(ROOT / "config/wsp/s1_lookup.json"))
    ap.add_argument("--opp-prior", default="data/cache/wsp_prior/public")
    ap.add_argument("--onnx", default=str(ROOT / "data/cache/onnx/tw40"))
    ap.add_argument("--budget", type=float, default=None,
                    help="the app's per-turn search budget (0 = unbounded, the parity setting; default: the app's own)")
    ap.add_argument("--out", default=str(ROOT / "data/cache/app/parity"))
    ap.add_argument("--no-compare", action="store_true", help="play the app game(s) only (gate C)")
    ap.add_argument("--undo-at", type=int, default=0,
                    help="practice game: undo at prompt N and surrender 3 prompts later (item 5, prefix replay)")
    ap.add_argument("--expect-refusal", action="store_true", help="the app must refuse mode product (gate D)")
    args = ap.parse_args(argv)
    if args.seed % 2:
        fail("--seed must be even (the bot's seat is the deal seed % 2)")

    a, b = args.pairs.split(":", 1)
    decks = {"A": deck_path(a).read_text(encoding="utf-8"), "B": deck_path(b).read_text(encoding="utf-8")}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = out_dir / "app.jsonl"
    if dump.exists():
        dump.unlink()

    server = Server(args, out_dir / "run", dump, args.budget, args.seed + args.start_at)
    results = []
    try:
        import asyncio

        for g in range(args.start_at, args.games):
            seed = args.seed + g
            # product_games' pair a:b is seat 0 = A, seat 1 = B and s_seat = seed % 2.
            bot, human = ("A", "B") if seed % 2 == 0 else ("B", "A")
            first = "bot" if seed % 2 == 0 else "me"
            print(f"product_app_parity: g={g} seed={seed} bot={bot} human={human} first={first}", flush=True)
            status = asyncio.run(play_game(server.port, server.token, decks[human], decks[bot], first,
                                           args.human_seed, practice=args.undo_at > 0, undo_at=args.undo_at))
            print(f"product_app_parity: g={g} answer {status}", flush=True)
            if args.expect_refusal:
                results.append(status)
                print(f"product_app_parity: g={g} answer: {status}", flush=True)
                continue
            if status != "ok":
                fail(f"the app's game {g} did not finish: {status}")
            if args.undo_at:
                # The undo test only needs the restarted game to reach a prompt again and end on a surrender.
                print(f"product_app_parity: g={g} undo at prompt {args.undo_at}: restarted game ended", flush=True)
                results.append({"undo": True})
                continue
            app_line = wait_game_line(dump, g - args.start_at + 1)
            print(
                f"product_app_parity: g={g} app: decisions={len(app_line['choices'])} "
                f"searched={app_line['n_searched']} winner={app_line['winner']} turns={app_line['turns']}",
                flush=True,
            )
            if args.no_compare:
                results.append(app_line)
                continue
            pg_out = out_dir / f"pg-{seed}.jsonl.gz"
            run_product_games(args, seed, args.human_seed, pg_out)
            cmp_cmd = [sys.executable, str(ROOT / "scripts/app/product_games_compare.py"), "--moves", "--strict",
                       "--host", str(dump), str(pg_out)]
            p = subprocess.run(cmp_cmd, cwd=str(ROOT), capture_output=True, text=True)
            print(p.stdout + p.stderr, flush=True)
            if p.returncode != 0:
                fail(f"gate B failed on g={g} (seed {seed}): see the comparison above")
            results.append(app_line)
    finally:
        server.stop()

    if args.expect_refusal:
        for r in results:
            if "features belief" not in r:
                fail(f"the refusal does not say how to build it: {r}")
            print(f"product_app_parity: refusal: {r}", flush=True)
        print("OK: mode product refused without the belief feature", flush=True)
    else:
        print(f"product_app_parity: games OK: {len(results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
