"""Web client W1 server tests (each < 5 min with `taskset -c 0-3`).

1. Full games: `mode=random` and a tiny random-init product, the client choosing
   random option indices until `result`; the record replays to the same winner.
2. Hidden-info: over a whole game, every code in the bot's hand or face-down
   zones never appears in any message to the client before it is public.
3. Token required (401 without it, WS closed without it).
4. `/img` cache hit, miss with a mocked fetch, and the offline fallback.
5. View schema check on every state.
"""

import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from decklight.decks import load_ydk
from decklight.edopro.bot import RandomBot
from decklight.edopro.product_bot import ProductDriver
from decklight.engine import constants as C
from decklight.engine.duel import DuelConfig
from decklight.engine.env import PyEnv
from decklight.engine.obs import Board
from decklight.model.bc_data import OBS_KEYS
from decklight.model.policy import PolicyNet
from decklight.web.server import create_app
from decklight.web.view import DB

FIXTURES = Path("tests/fixtures/decks")
TOKEN = "test-token"
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _shipped_bundles_only(monkeypatch):
    """Scan the bundles that are in git (`config/bots/`), not the user's own `bots/`.

    `bots/*` is gitignored local state (AGENTS: v0, no compatibility shims). A stale bundle
    there (e.g. one pinning an embeddings file that was archived to cold storage) makes
    `create_app` refuse to start, which is the app's business, not this file's: these tests
    check the server, and the shipped bundles are the ones every checkout has.
    """
    import decklight.play.bundle as play_bundle

    monkeypatch.setattr(play_bundle, "DEFAULT_BUNDLE_DIRS", (REPO / "config" / "bots",))


def _tiny_forward():
    decks = [load_ydk(p) for p in sorted(FIXTURES.glob("*.ydk"))]
    codes = sorted({c for d in decks for c in list(d.main) + list(d.extra)} - {0})
    rng = np.random.default_rng(0)
    n = len(codes)
    emb = {
        "codes": np.array(codes),
        "card": rng.normal(size=(n, 8)).astype(np.float32),
        "effects": rng.normal(size=(n, 2, 8)).astype(np.float32),
        "n_effects": np.ones(n, np.int64),
    }
    net = PolicyNet(emb, d=16, layers=1, heads=2, dropout=0.0).eval()

    @torch.no_grad()
    def forward(obs_list):
        t = {k: torch.from_numpy(np.ascontiguousarray(np.stack([o[k] for o in obs_list]))) for k in OBS_KEYS}
        return net(t).numpy()

    return forward


class _TinyLauncher:
    """A ProductLauncher-shaped stub holding the tiny model (no checkpoints)."""

    def __init__(self, forward) -> None:
        self.forward = forward
        self.value = None  # fast mode: no value net (winchance stays null)

    def start_duel(
        self, engine, config, bot_seat, *, game_seed, ws_seed, human_fn=None, prefix=(), prefix_decisions=None
    ):
        return ProductDriver(
            engine,
            config,
            bot_seat=bot_seat,
            base_logits=self.forward,
            value=None,
            search_kwargs={},
            game_seed=game_seed,
            ws_seed=ws_seed,
            fast=True,
            human_fn=human_fn,
            prefix=prefix,
            prefix_decisions=prefix_decisions,
        ).start()

    def record_info(self, seed: int) -> dict:
        return {"ckpt": "tiny-test", "fast": True, "game_seed": seed, "search": "tiny"}


class _TinyValueLauncher(_TinyLauncher):
    """Tiny launcher with a spied value net: `value` records every obs batch it
    gets (the server's winchance path only; the driver runs value-free)."""

    def __init__(self, forward) -> None:
        super().__init__(forward)
        self.seen: list[dict] = []

        def value(batch):
            import numpy as _np

            self.seen.append({k: _np.array(v) for k, v in batch.items()})
            n = next(iter(batch.values())).shape[0]
            return _np.zeros(n, dtype=_np.float32)

        self.value = value


def _make_app(tmp_path, engine, mode_factory=None):
    def make_opponent(mode):
        if mode_factory is not None:
            return mode_factory(mode)
        return RandomBot(1234)

    return create_app(
        token=TOKEN,
        engine=engine,
        make_opponent=make_opponent,
        record_root=tmp_path / "runs",
        pics_dir=tmp_path / "pics",
    )


def _client(app):
    return TestClient(app)


# --- schema ---

_CARD_KEYS = {
    "uid": str,
    "code": int,
    "faceup": bool,
    "pos": (str, type(None)),
    "atk": int,
    "def": int,
    "level": int,
    "rank": int,
    "link": int,
    "counters": int,
    "overlays": list,
}
_SIDE_KEYS = {
    "lp": int,
    "deck": int,
    "extra_count": int,
    "hand": list,
    "mzone": list,
    "emz": list,
    "szone": list,
    "field": (dict, type(None)),
    "gy": list,
    "banished": list,
    "extra": list,
}


def _check_card(card, where: str) -> None:
    assert isinstance(card, dict), f"{where}: card is not a dict"
    assert set(card) == set(_CARD_KEYS) | {"name"}, f"{where}: card keys {sorted(card)}"
    for k, types in _CARD_KEYS.items():
        assert isinstance(card[k], types), f"{where}: card[{k}]={card[k]!r}"
    assert card["name"] is None or isinstance(card["name"], str), where
    if card["code"] == 0:
        assert card["name"] is None, f"{where}: hidden card has a name"
    else:
        assert card["name"], f"{where}: visible card has no name"
    assert card["pos"] in ("atk", "def", "set", None), f"{where}: pos {card['pos']!r}"
    for sub in card["overlays"]:
        _check_card(sub, f"{where}/overlay")


_RAW_FMT = re.compile(r"%l|%d|%s")


def _check_no_placeholders(msg: dict) -> None:
    """EDOPro printf placeholders (%ls, %d, %s) never reach the player."""
    texts = [e["text"] for e in msg["log"]]
    if msg["prompt"] is not None:
        p = msg["prompt"]
        texts.append(p["text"])
        texts += [o["label"] for o in p["options"]] + [o["effect"] or "" for o in p["options"]]
    bad = [t for t in texts if _RAW_FMT.search(t)]
    assert not bad, f"raw format placeholders shown: {bad[:3]}"


def _check_state(msg: dict) -> None:
    _check_no_placeholders(msg)
    assert msg["t"] == "state"
    view = msg["view"]
    assert set(view) == {"turn", "phase", "turn_player", "you", "bot", "chain"}
    assert isinstance(view["turn"], int) and view["turn"] >= 1
    assert view["phase"] in ("draw", "standby", "main1", "battle", "main2", "end")
    assert view["turn_player"] in ("you", "bot")
    for side_name in ("you", "bot"):
        side = view[side_name]
        assert set(side) == set(_SIDE_KEYS), f"{side_name}: {sorted(side)}"
        for k, types in _SIDE_KEYS.items():
            assert isinstance(side[k], types), f"{side_name}.{k}"
        assert len(side["mzone"]) == 5 and len(side["emz"]) == 2
        assert len(side["szone"]) == 5
        for zone in ("hand", "mzone", "emz", "szone", "gy", "banished", "extra"):
            for c in side[zone]:
                if c is not None:
                    _check_card(c, f"{side_name}.{zone}")
        if side["field"] is not None:
            _check_card(side["field"], f"{side_name}.field")
    for link in view["chain"]:
        assert set(link) == {"card", "controller"}
        assert link["controller"] in ("you", "bot")
        _check_card(link["card"], "chain")
    prompt = msg["prompt"]
    if prompt is not None:
        # i18n Phase 0: the prompt carries `{msg, args}` beside `text`, and a card prompt a
        # pure-data `pick` (the client never parses the English ` (pick …)` suffix).
        assert set(prompt) - {"msg", "args", "pick"} == {"id", "kind", "text", "card", "options", "min", "max"}
        assert isinstance(prompt.get("msg"), str) and isinstance(prompt.get("args"), dict)
        assert ("pick" in prompt) == (prompt["kind"] == "card")
        assert isinstance(prompt["id"], int) and isinstance(prompt["text"], str)
        assert prompt["kind"] in (
            "idle",
            "battle",
            "chain",
            "card",
            "yesno",
            "effectyn",
            "option",
            "position",
            "place",
            "announce",
            "sort",
            "counter",
        )
        assert isinstance(prompt["min"], int) and isinstance(prompt["max"], int)
        if prompt["card"] is not None:
            _check_card(prompt["card"], "prompt.card")
        assert len(prompt["options"]) > 1
        for o in prompt["options"]:
            assert set(o) - {"msg", "args"} == {"index", "verb", "label", "card", "where", "effect",
                                                "position"}
            assert ("msg" in o) == ("args" in o)
            assert isinstance(o["index"], int) and isinstance(o["label"], str)
            assert isinstance(o["verb"], str) and o["label"]
            if o["card"] is not None:
                _check_card(o["card"], "prompt.option.card")
            if o["where"] is not None:
                assert set(o["where"]) == {"side", "zone", "seq"}
                assert o["where"]["side"] in ("you", "bot")
                assert o["where"]["zone"] in (
                    "hand",
                    "mzone",
                    "emz",
                    "szone",
                    "field",
                    "gy",
                    "banished",
                    "extra",
                    "deck",
                )
            assert o["effect"] is None or isinstance(o["effect"], str)
    assert isinstance(msg["log"], list)
    for e in msg["log"]:
        assert set(e) - {"msg", "args"} == {"n", "actor", "text", "card", "kind", "neg"}
        assert ("msg" in e) == ("args" in e)
        assert e["neg"] is None
        assert e["actor"] in ("you", "bot", "system") and isinstance(e["text"], str)
        if e["card"] is not None:
            _check_card(e["card"], "log.card")
    assert msg["thinking"] is None or (
        set(msg["thinking"]) == {"seconds"} and isinstance(msg["thinking"]["seconds"], float)
    )
    assert msg["result"] is None or (
        set(msg["result"]) == {"winner", "reason"}
        and msg["result"]["winner"] in ("you", "bot")
        and isinstance(msg["result"]["reason"], str)
    )
    st = msg.get("stats")
    if st is not None:
        for k in (
            "turn",
            "lp_you",
            "lp_bot",
            "dealt_you",
            "dealt_bot",
            "adv_you",
            "adv_bot",
            "adv_diff",
            "windows_used",
            "windows_total",
            "neg_you",
            "neg_were_you",
            "neg_bot",
            "neg_were_bot",
            "chart_labels",
            "chart_you",
            "chart_bot",
            "moments",
            "ledger",
            "opp_seen",
            "you_used",
        ):
            assert k in st, f"stats missing {k}"
        assert st["windows_used"] <= st["windows_total"]
        assert len(st["chart_labels"]) == len(st["chart_you"]) == len(st["chart_bot"])
        assert len(st["moments"]) <= 5


def _codes_in_state(msg: dict) -> tuple[set[int], str]:
    """All card codes shown in a state message + its full text for name checks."""
    codes: set[int] = set()

    def walk(card) -> None:
        if card is None:
            return
        if card["code"]:
            codes.add(card["code"])
        for sub in card["overlays"]:
            walk(sub)

    for side_name in ("you", "bot"):
        side = msg["view"][side_name]
        for zone in ("hand", "mzone", "emz", "szone", "gy", "banished", "extra"):
            for c in side[zone]:
                walk(c)
        walk(side["field"])
    for link in msg["view"]["chain"]:
        walk(link["card"])
    if msg["prompt"] is not None:
        walk(msg["prompt"]["card"])
        for o in msg["prompt"]["options"]:
            walk(o["card"])
    for e in msg["log"]:
        walk(e["card"])
    st = msg.get("stats") or {}
    for lst_key in ("opp_seen", "you_used"):
        for e in st.get(lst_key) or []:
            if isinstance(e, dict) and e.get("code"):
                codes.add(int(e["code"]))

    # Name checks scan everything except effect descriptions: a public card's effect text may name a hidden card
    # ("... using \"Fallen of Albaz\" as material") without revealing it (NOTEBOOK 2026-10-17).
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "effect"}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    return codes, json.dumps(strip(msg))


# --- game driver ---


def _play_to_end(ws, rng, *, collect=None) -> dict:
    """Answer every prompt with a random option until `result`; returns the last state."""
    states = 0
    while True:
        raw = ws.receive_text()
        msg = json.loads(raw)
        if msg.get("t") == "error":
            raise AssertionError(f"server error: {msg['text']}")
        assert msg.get("t") == "state", f"unexpected message {msg.get('t')}"
        _check_state(msg)
        if collect is not None:
            collect.append(msg)
        states += 1
        assert states < 20000, "game did not finish (random play exploded?)"
        if msg["result"] is not None:
            return msg
        if msg["prompt"] is not None:
            n = len(msg["prompt"]["options"])
            ws.send_json({"t": "choose", "prompt": msg["prompt"]["id"], "index": rng.randrange(n)})


def _new_game(ws, human_text: str, bot_text: str, **kw) -> None:
    msg = {
        "t": "new_game",
        "deck": {"ydk": human_text},
        "bot_deck": {"ydk": bot_text},
        "first": "me",
        "mode": "random",
    }
    msg.update(kw)
    ws.send_json(msg)


def _hidden_codes_of(env, human: int) -> set[int]:
    """Bot codes the human must not see at the env's current state."""
    bot = 1 - human
    duel = env.duel
    visible = Board(duel, human).visible_codes()
    hidden = set()
    for loc in (C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE, C.LOCATION_REMOVED, C.LOCATION_EXTRA):
        for c in duel.query_location(bot, loc):
            if c is not None and c.code and c.code not in visible:
                hidden.add(c.code)
    return hidden


def _verify_no_leak(engine, cfg, human_seat: int, choices: list[int], messages: list[dict]) -> None:
    """Every code in the bot's hand/face-down zones never reaches the client
    before it is public: each state's `log` carries absolute history indices
    (`n`), and the replay is deterministic, so message with max-n h is checked
    against the hidden set after replaying h choices. Offline (no live queries,
    which would race the server thread)."""
    hs = []
    run_h = 0
    for m in messages:
        # history length at send time: every session step appends exactly one
        # history entry, and non-peek sends deliver every entry exactly once, so
        # the running max of `n` is the send-time length (header-only states,
        # e.g. the first prompt with no auto-steps before it, reuse the last).
        run_h = max(run_h, max((e["n"] for e in m["log"]), default=0))
        hs.append(run_h)
    needed = set(hs)
    hidden_by_h: dict[int, set[int]] = {}
    env = PyEnv(engine, cfg, auto_single=False)
    env.reset()
    # Codes revealed by announcement: a public history entry (e.g. the bot
    # activating a card from its hand), a chain link (every chained card is
    # announced), or an engine confirm (searches, looks, set-confirms, all
    # shown to both players) makes the code public from then on, even while
    # the card is still physically hidden - the same rules the model's own
    # observation follows (`obs.history_entry.public`, `obs.chain_array`).
    from decklight.engine.query import parse_chain

    revealed: set[int] = set()

    def note_revealed() -> None:
        for ch in parse_chain(env.duel.query_field()):
            if ch.code:
                revealed.add(ch.code)

    def note_confirmed(prev_trace: int) -> int:
        """Codes the engine revealed via MSG_CONFIRM_CARDS (searches, looks,
        set-confirms: the cues surface them, and EDOPro shows them to both
        players, so they are public from then on). Returns the new trace len."""
        import struct

        trace = env.duel.trace
        for raw in trace[prev_trace:]:
            if raw[0] != C.MSG_CONFIRM_CARDS or len(raw) < 6:
                continue
            (count,) = struct.unpack_from("<I", raw, 2)
            pos = 6
            for _ in range(count):
                if pos + 10 > len(raw):
                    break
                (code,) = struct.unpack_from("<I", raw, pos)
                if code:
                    revealed.add(code)
                pos += 10
        return len(trace)

    prev_trace = note_confirmed(0)
    note_revealed()
    if 0 in needed:
        hidden_by_h[0] = _hidden_codes_of(env, human_seat) - revealed
    assert len(choices) >= max(needed)
    for h_cur in range(1, max(needed) + 1):
        env.step(int(choices[h_cur - 1]))
        entry = env.history[h_cur - 1]
        if entry.public and entry.row[2]:
            revealed.add(entry.row[2])
        prev_trace = note_confirmed(prev_trace)
        note_revealed()
        if h_cur in needed:
            hidden_by_h[h_cur] = _hidden_codes_of(env, human_seat) - revealed
    names = DB.names()
    bad: list[str] = []
    for m, h in zip(messages, hs):
        codes, text = _codes_in_state(m)
        for code in sorted(hidden_by_h[h] & codes):
            bad.append(f"history {h}: hidden code {code} shown")
        for code in sorted(hidden_by_h[h]):
            nm = names.get(code, "")
            if nm and nm in text:
                bad.append(f"history {h}: hidden name {nm!r} shown")
    assert not bad, f"hidden info leaked: {bad[:5]}"


def _full_game(tmp_path, engine, mode, make_opponent=None, seed=0):
    app = _make_app(tmp_path, engine, mode_factory=make_opponent)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    rng = random.Random(seed)
    messages: list[dict] = []
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        lobby = json.loads(ws.receive_text())
        assert lobby["t"] == "lobby" and lobby["decks"], "no lobby on connect"
        _new_game(ws, human_text, bot_text, mode=mode)
        last = _play_to_end(ws, rng, collect=messages)
    assert messages, "no states received"
    return app, last, messages, human_text, bot_text


def _replay_record(engine, record_root: Path, last: dict, decks: tuple) -> tuple[dict, object]:
    subs = [p for p in record_root.iterdir() if p.is_dir()]
    assert len(subs) == 1 and (subs[0] / "human.ydk").is_file()
    rec = json.loads((subs[0] / "game.jsonl").read_text())
    human, bot = decks
    cfg = (
        DuelConfig(human, bot, seed=rec["seed"])
        if rec["human_seat"] == 0
        else DuelConfig(bot, human, seed=rec["seed"])
    )
    assert rec["auto_single"] is False
    assert len(rec["actors"]) == len(rec["choices"]) and rec["choices"]
    env = PyEnv.replay(engine, cfg, rec["choices"], auto_single=False)
    assert env.done and env.winner == rec["winner"]
    want = "you" if rec["winner"] == rec["human_seat"] else "bot"
    assert last["result"]["winner"] == want
    return rec, cfg


# --- 1. full games ---


def test_full_game_random(tmp_path, engine):
    from decklight.decks import parse_ydk

    app, last, messages, human_text, bot_text = _full_game(tmp_path, engine, "random")
    _ = app
    human, bot = parse_ydk(human_text), parse_ydk(bot_text)
    rec, cfg = _replay_record(engine, tmp_path / "runs", last, (human, bot))
    assert rec["winner"] in (0, 1) and rec["turns"] > 0
    assert "product" not in rec
    _verify_no_leak(engine, cfg, rec["human_seat"], rec["choices"], messages)


def test_full_game_tiny_product(tmp_path, engine):
    from decklight.decks import parse_ydk

    forward = _tiny_forward()
    app, last, messages, human_text, bot_text = _full_game(
        tmp_path, engine, "product", make_opponent=lambda mode: _TinyLauncher(forward)
    )
    _ = app
    human, bot = parse_ydk(human_text), parse_ydk(bot_text)
    rec, cfg = _replay_record(engine, tmp_path / "runs", last, (human, bot))
    assert rec["winner"] in (0, 1)
    assert rec["product"]["ckpt"] == "tiny-test"
    _verify_no_leak(engine, cfg, rec["human_seat"], rec["choices"], messages)


# --- 2. hidden-info on another seed ---


def test_hidden_info_over_full_game(tmp_path, engine):
    from decklight.decks import parse_ydk

    app, last, messages, human_text, bot_text = _full_game(tmp_path, engine, "random", seed=1)
    _ = app
    human, bot = parse_ydk(human_text), parse_ydk(bot_text)
    rec, cfg = _replay_record(engine, tmp_path / "runs", last, (human, bot))
    _verify_no_leak(engine, cfg, rec["human_seat"], rec["choices"], messages)


# --- 3. token ---


def test_token_required(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    client = _client(app)
    r = client.get("/card/14558128")
    assert r.status_code == 401
    r = client.get("/img/14558128.jpg?size=small")
    assert r.status_code == 401
    r = client.get("/")
    assert r.status_code == 401
    r = client.get("/card/14558128", params={"t": TOKEN})
    assert r.status_code == 200 and r.json()["code"] == 14558128
    try:
        with client.websocket_connect("/ws"):
            raise AssertionError("websocket without token was accepted")
    except Exception as e:  # noqa: BLE001 -- any close/reject proves the token gate
        assert "accepted" not in str(e)


def test_brand_assets_no_token(tmp_path, engine):
    """Decklight brand files are public static files (the token gate is only
    for game data); the lobby page itself carries the new name."""
    client = _client(_make_app(tmp_path, engine))
    r = client.get("/assets/decklight-icon-32.png", params={"t": TOKEN})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    r = client.get("/manifest.webmanifest")
    assert r.status_code == 200 and "manifest" in r.headers["content-type"]
    body = r.json()
    assert body["name"] == "decklight" and body["short_name"] == "decklight"
    assert {"192x192", "512x512"} <= {i["sizes"] for i in body["icons"]}
    r = client.get("/", params={"t": TOKEN})
    assert r.status_code == 200 and "<title>decklight</title>" in r.text


# --- 4. images and card text ---

JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg"


def test_img_cache_hit(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    pics = tmp_path / "pics" / "small"
    pics.mkdir(parents=True)
    (pics / "123.jpg").write_bytes(JPEG)
    r = _client(app).get("/img/123.jpg", params={"t": TOKEN, "size": "small"})
    assert r.status_code == 200 and r.content == JPEG


def test_img_miss_then_cache(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    app = _make_app(tmp_path, engine)
    calls = []
    monkeypatch.setattr(S, "_fetch_img", lambda url, timeout=5.0: calls.append(url) or JPEG)
    client = _client(app)
    r = client.get("/img/456.jpg", params={"t": TOKEN, "size": "small"})
    assert r.status_code == 200 and r.content == JPEG
    assert len(calls) == 1 and "456.jpg" in calls[0]
    assert (tmp_path / "pics" / "small" / "456.jpg").is_file()
    monkeypatch.setattr(S, "_fetch_img", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    r = client.get("/img/456.jpg", params={"t": TOKEN, "size": "small"})
    assert r.status_code == 200 and r.content == JPEG  # served from cache


def test_img_offline_fallback_and_back(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    app = _make_app(tmp_path, engine)
    monkeypatch.setattr(S, "_fetch_img", lambda *a, **k: (_ for _ in ()).throw(OSError("off")))
    client = _client(app)
    r = client.get("/img/789.jpg", params={"t": TOKEN})
    assert r.status_code == 200 and r.headers["content-type"] == "image/svg+xml"
    r = client.get("/img/0.jpg", params={"t": TOKEN})
    assert r.status_code == 200 and r.headers["content-type"] == "image/svg+xml"


def test_img_throttle_rate_dedupe_and_429(monkeypatch):
    """Upstream image fetches stay under YGOPRODeck's 20 req/s, one per image, and stop after a 429."""
    import asyncio
    import itertools
    import time
    import urllib.error

    import decklight.web.server as S

    calls: list[tuple[str, float]] = []

    def fake(url, timeout=5.0):
        calls.append((url, time.monotonic()))
        time.sleep(0.005)  # a network round trip: the duplicate requests arrive while the first is in flight
        if "bad" in url:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        return JPEG

    monkeypatch.setattr(S, "_fetch_img", fake)
    t = S.ImgThrottle()
    t.RATE = 50.0  # same logic, faster test

    async def run():
        urls = [f"u{i}" for i in range(10)] * 3  # 30 requests, 10 distinct images, all at once
        res = await asyncio.gather(*(t.fetch(u) for u in urls))
        assert all(r == JPEG for r in res)
        assert len(calls) == 10, "one upstream fetch per image"
        gaps = [b[1] - a[1] for a, b in itertools.pairwise(calls)]
        assert min(gaps) >= 1 / t.RATE * 0.9, gaps
        assert await t.fetch("bad") is None
        n = len(calls)
        assert await t.fetch("u-new") is None and len(calls) == n, "paused after a 429"

    asyncio.run(run())


def test_card_json(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    r = _client(app).get("/card/14558128", params={"t": TOKEN})
    body = r.json()
    assert body["name"] == "Ash Blossom & Joyous Spring"
    assert body["level"] == 3 and body["atk"] == 0 and body["def"] == 1800
    assert "Tuner" in body["type_str"] and body["text"]


def _locale_table(root: Path, tag: str, rows: list[tuple]):
    """A per-locale card-text table as scripts/app/build_card_text.py writes it (`texts` + `meta`)."""
    import sqlite3

    path = root / tag / "texts.cdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT, pend_desc TEXT, monster_desc TEXT)"
    )
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.executemany("INSERT INTO texts VALUES (?,?,?,?,NULL)", rows)
    con.execute("INSERT INTO meta VALUES ('lang', ?)", (tag,))
    con.execute("INSERT INTO meta VALUES ('count', ?)", (str(len(rows)),))
    con.commit()
    con.close()
    return path


def test_card_lang_falls_back_per_field(tmp_path, engine, monkeypatch):
    """`/card/{code}?lang=pt-BR`: localized fields where the table has them, English with matching `lang` markers
    everywhere else; no `lang` or `en` keeps the old payload byte-identical (plan docs/plans/i18n.md §6)."""
    from decklight.web import server

    _locale_table(
        tmp_path / "locale",
        "pt-BR",
        [(14558128, "Flor de Cinzas & Primavera Alegre", "Quando um card ou efeito for ativado: descarte.", None)],
    )
    monkeypatch.setattr(server, "LOCALE_ROOT", tmp_path / "locale")
    client = _client(_make_app(tmp_path, engine))
    translated = client.get("/card/14558128", params={"t": TOKEN, "lang": "pt-BR"}).json()
    assert translated["name"] == "Flor de Cinzas & Primavera Alegre"
    assert translated["desc"] == "Quando um card ou efeito for ativado: descarte."
    assert translated["lang"] == {"name": "pt-BR", "desc": "pt-BR", "pend_desc": "en"}
    assert translated["text"], "the English base text stays"
    # The base language resolves to the one loaded tag of that language (`pt` -> `pt-BR`).
    assert client.get("/card/14558128", params={"t": TOKEN, "lang": "pt"}).json()["lang"]["name"] == "pt-BR"
    # A card the locale has no text for: English values, `en` markers.
    other = client.get("/card/89631139", params={"t": TOKEN, "lang": "pt-BR"}).json()
    assert other["name"] == "Blue-Eyes White Dragon"
    assert other["lang"] == {"name": "en", "desc": "en", "pend_desc": "en"}
    # An unknown tag answers in English too, with the markers.
    unknown = client.get("/card/14558128", params={"t": TOKEN, "lang": "tlh"}).json()
    assert unknown["lang"]["name"] == "en" and unknown["name"] == "Ash Blossom & Joyous Spring"
    # A Pendulum card: `desc` keeps the combined text and `pend_desc` is its English pendulum part.
    pend = client.get("/card/41546", params={"t": TOKEN, "lang": "pt-BR"}).json()
    assert pend["pend_desc"].startswith("During your Main Phase")
    assert pend["lang"]["pend_desc"] == "en"
    # No `lang`, or English: exactly today's payload (no new keys).
    plain = client.get("/card/14558128", params={"t": TOKEN}).json()
    assert "desc" not in plain and "pend_desc" not in plain and "lang" not in plain
    assert client.get("/card/14558128", params={"t": TOKEN, "lang": "en"}).json() == plain


def test_lobby_card_locales(tmp_path, engine, monkeypatch):
    """The lobby lists the card-text languages whose tables open (an unreadable table is English, not offered)."""
    from decklight.web import server

    _locale_table(tmp_path / "locale", "pt-BR", [(14558128, "Flor de Cinzas", "Quando.", None)])
    (tmp_path / "locale" / "xx").mkdir(parents=True)
    (tmp_path / "locale" / "xx" / "texts.cdb").write_bytes(b"not a database")
    monkeypatch.setattr(server, "LOCALE_ROOT", tmp_path / "locale")
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        lobby = json.loads(ws.receive_text())
    assert lobby["t"] == "lobby"
    assert lobby["card_locales"] == ["pt-BR"]


# --- 5. surrender, resync, takeover ---


def test_surrender_resync_takeover(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws1:
        json.loads(ws1.receive_text())  # lobby
        _new_game(ws1, human_text, bot_text, mode="random")
        # wait for the first prompt: advance is fully idle, nothing in flight
        for _ in range(1000):
            first = json.loads(ws1.receive_text())
            assert first["t"] == "state"
            if first["prompt"] is not None:
                break
        with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws2:
            assert json.loads(ws2.receive_text())["t"] == "lobby"
            # a live game also pushes a full state on connect; resync sends another
            ws2.send_json({"t": "resync"})
            full = json.loads(ws2.receive_text())
            assert full["t"] == "state"
            _check_state(full)
            assert full["prompt"] is not None  # the full log + current prompt
            assert full["prompt"]["id"] == first["prompt"]["id"]
            ws2.send_json({"t": "surrender"})
            for _ in range(5):
                last = json.loads(ws2.receive_text())
                assert last["t"] == "state"
                _check_state(last)
                if last["result"] is not None:
                    break
            assert last["result"] == {"winner": "bot", "reason": "surrender"}
            # The surrendered game is over although its env is not done: no second surrender, no move
            # (2026-11-02: both used to go through, and the second surrender wrote a second record).
            ws2.send_json({"t": "surrender"})
            err = json.loads(ws2.receive_text())
            assert err["t"] == "error" and err["text"] == "no active game (send new_game first)"
            assert err["msg"] == "server.err.no_active_game" and err["args"] == {}
            ws2.send_json({"t": "choose", "prompt": first["prompt"]["id"], "index": 0})
            err = json.loads(ws2.receive_text())
            assert err["t"] == "error" and err["text"] == "no active game (send new_game first)"
            assert err["msg"] == "server.err.no_active_game" and err["args"] == {}
    subs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(subs) == 1
    rec = json.loads((subs[0] / "game.jsonl").read_text())
    assert rec["surrendered"] is True and rec["auto_single"] is False


def _records(tmp_path) -> list[dict]:
    root = tmp_path / "runs"
    return [json.loads((p / "game.jsonl").read_text()) for p in sorted(root.iterdir()) if p.is_dir()]


def test_chain_auto_vs_all(tmp_path, engine):
    """Auto (default) skips quiet chain windows server-side (logged as system
    "(auto-passed)"), All shows every one; both records replay and carry meta."""
    from decklight.decks import parse_ydk

    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    out = {}
    for chain in ("auto", "all"):
        app = _make_app(tmp_path / chain, engine)
        msgs: list[dict] = []
        with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
            ws.receive_text()
            _new_game(ws, human_text, bot_text, chain=chain, seed=3)
            last = _play_to_end(ws, random.Random(3), collect=msgs)
        rec, _ = _replay_record(
            engine, tmp_path / chain / "runs", last, (parse_ydk(human_text), parse_ydk(bot_text))
        )
        assert rec["chain"] == chain and rec["mode"] == "random"
        assert rec["human_deck"] == "pasted" and rec["bot_deck"] == "pasted"
        assert (next((tmp_path / chain / "runs").iterdir()) / "bot.ydk").is_file()
        auto = [e for m in msgs for e in m["log"] if e["text"] == "(auto-passed)"]
        assert all(e["actor"] == "system" and e["card"] is None for e in auto)
        out[chain] = len(auto)
    assert out["auto"] > 0, "auto never passed a quiet chain window"
    assert out["all"] == 0


class _SlowLauncher(_TinyLauncher):
    def __init__(self, forward, delay: float) -> None:
        def slow(obs_list):
            time.sleep(delay)
            return forward(obs_list)

        super().__init__(slow)


def test_surrender_while_bot_thinks(tmp_path, engine):
    """Surrender cuts through a thinking product bot within ~1 s, and the abandoned
    driver does not write a second (diverged) record."""
    forward = _tiny_forward()
    # each forward outlasts the server's 1 s thinking ticker, so a thinking state is always sent; at 0.5 s a short
    # bot turn could finish unseen and the loop below waited forever at the human's prompt (NOTEBOOK 2026-10-17)
    app = _make_app(tmp_path, engine, mode_factory=lambda m: _SlowLauncher(forward, 1.3))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product", first="bot")
        for _ in range(2000):
            m = json.loads(ws.receive_text())
            assert m["t"] == "state" and m["result"] is None
            if m["thinking"] is not None and m["prompt"] is None:
                break
            assert m["prompt"] is None, "the bot's turn ended before a thinking state was seen"
        else:
            raise AssertionError("bot never reported thinking")
        t0 = time.monotonic()
        ws.send_json({"t": "surrender"})
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m.get("result") is not None:
                break
        dt = time.monotonic() - t0
        assert m["result"] == {"winner": "bot", "reason": "surrender"}
        assert dt < 1.5, f"surrender took {dt:.2f}s"
    time.sleep(1.0)  # let the abandoned step unwind
    recs = _records(tmp_path)
    assert len(recs) == 1 and recs[0]["surrendered"] and not recs[0].get("diverged")
    assert recs[0]["mode"] == "product"


def test_settings_message(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "settings", "chain": "bogus"})
        assert json.loads(ws.receive_text())["t"] == "error"
        ws.send_json({"t": "settings", "chain": "all"})
        ws.send_json({"t": "resync"})
        assert json.loads(ws.receive_text())["t"] == "lobby"


# --- 6. protocol errors ---


def test_choose_errors(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "choose", "prompt": 0, "index": 0})
        assert json.loads(ws.receive_text())["t"] == "error"  # no game yet
        ws.send_json({"t": "new_game", "deck": {"ydk": "nonsense"}, "mode": "random"})
        assert json.loads(ws.receive_text())["t"] == "error"  # illegal deck
        ws.send_json({"t": "bogus"})
        assert json.loads(ws.receive_text())["t"] == "error"  # unknown type


# --- 7. prompt cards and texts on a real phone game (Mitsurugi, 2026-10-16) ---


def test_user_record_prompts(engine):
    """Replays the user's game through the builders: the position prompt shows the
    Ritual monster (not the Ritual Spell on the chain), Deck searches send the
    cards face-up with codes, and no raw %ls reaches any prompt."""
    from decklight.web.view import build_prompt

    d = Path("tests/fixtures/web/mitsurugi-20261016")
    rec = json.loads((d / "game.jsonl").read_text())
    human, bot = load_ydk(d / "human.ydk"), load_ydk(d / "bot.ydk")
    cfg = (
        DuelConfig(human, bot, seed=rec["seed"])
        if rec["human_seat"] == 0
        else DuelConfig(bot, human, seed=rec["seed"])
    )
    env = PyEnv.replay(engine, cfg, [], auto_single=False)
    hs = rec["human_seat"]
    seen = set()
    for choice in rec["choices"]:
        p = build_prompt(env, hs, 1)
        if p is not None:
            texts = (
                [p["text"]] + [o["label"] for o in p["options"]] + [o["effect"] or "" for o in p["options"]]
            )
            assert not [t for t in texts if _RAW_FMT.search(t)], texts
            if p["kind"] == "position":
                seen.add("position")
                assert p["card"]["name"] != "Mitsurugi Mirror" and p["card"]["atk"] > 0, p["card"]
            if p["kind"] == "card" and "add to your hand" in p["text"]:
                seen.add("search")
                for o in p["options"]:
                    if o["verb"] == "select":
                        assert o["card"]["code"] and o["card"]["faceup"], o["card"]
            if p["kind"] == "effectyn":
                seen.add("effectyn")
        env.step(choice)
    assert seen == {"position", "search", "effectyn"}, seen


# --- 8. win chance (off by default, human obs only) ---


def _play_product_value(tmp_path, engine, *, winchance: bool, seed=0, first="bot"):
    """A full tiny-product game with a spied value net; returns (app, launcher, states)."""
    forward = _tiny_forward()
    launcher = _TinyValueLauncher(forward)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: launcher)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    states: list[dict] = []
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        assert json.loads(ws.receive_text())["t"] == "lobby"
        if winchance:
            ws.send_json({"t": "settings", "chain": "auto", "winchance": True})
        msg = {
            "t": "new_game",
            "deck": {"ydk": human_text},
            "bot_deck": {"ydk": bot_text},
            "first": first,
            "mode": "product",
        }
        ws.send_json(msg)
        _play_to_end(ws, random.Random(seed), collect=states)
    return app, launcher, states


def _check_winchance_shape(wc: dict) -> None:
    assert set(wc) == {"p", "turn", "history"}
    assert isinstance(wc["turn"], int) and wc["turn"] >= 1
    assert 0.03 <= wc["p"] <= 0.97
    assert wc["history"], "history must hold every sample so far"
    for t, p in wc["history"]:
        assert isinstance(t, int) and 0.03 <= p <= 0.97
    assert wc["p"] == wc["history"][-1][1] and wc["turn"] == wc["history"][-1][0]


def test_winchance_off_by_default(tmp_path, engine):
    _, launcher, states = _play_product_value(tmp_path, engine, winchance=False)
    assert states, "no states received"
    for m in states:
        assert m.get("winchance") is None, "the switch is off: winchance must be null"
        assert "winchance" not in (m.get("stats") or {}), "no stats win-chance field while off"
    assert launcher.seen == [], "no value forward while the switch is off"


def test_winchance_on_product(tmp_path, engine):
    from decklight.decks import parse_ydk

    app, launcher, states = _play_product_value(tmp_path, engine, winchance=True)
    assert states, "no states received"
    first_prompt = next(i for i, m in enumerate(states) if m["prompt"] is not None)
    assert first_prompt > 0, "the bot starts: states before the first human prompt exist"
    for m in states[:first_prompt]:
        assert m.get("winchance") is None, "no value before the first human decision"
        assert "winchance" not in (m.get("stats") or {})
    for m in states[first_prompt:]:
        assert m.get("winchance") is not None, "the last value is kept between human decisions"
        _check_winchance_shape(m["winchance"])
        st = m.get("stats") or {}
        assert "winchance" in st, "stats carry the history while on"
        assert st["winchance"]["history"] == m["winchance"]["history"]
    # The leak guard: every value call saw a genuine human-seat observation of
    # this game (rebuilt by replay), each at a distinct human decision.
    assert launcher.seen, "the value net was never called"
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    rec, cfg = _replay_record(
        engine, tmp_path / "runs", states[-1], (parse_ydk(human_text), parse_ydk(bot_text))
    )
    env = PyEnv.replay(engine, cfg, [], auto_single=False)
    hs = rec["human_seat"]
    first_player = env.duel.first_player
    want = []  # (turn, obs) at every human multi-option decision
    for choice in rec["choices"]:
        if env.done:
            break
        if env.player == hs and len(env.opts) > 1:
            want.append(
                (
                    int(env.duel.turn),
                    {k: np.ascontiguousarray(v)[np.newaxis, ...] for k, v in env._observe().items()},
                )
            )
        env.step(int(choice))
    assert len(launcher.seen) <= len(want), "more value calls than human decisions"
    matched = []
    for batch in launcher.seen:
        assert batch["global"].shape[0] == 1
        g = batch["global"][0]
        assert int(g[4]) == int(first_player == hs), "value obs is not the human seat's"
        hits = [i for i, (_, w) in enumerate(want) if all(np.array_equal(batch[k], w[k]) for k in w)]
        assert hits, "value obs matches no human decision of this game"
        matched.extend(hits)
    assert len(set(matched)) == len(matched) == len(launcher.seen), (
        "each value call must sit at a distinct human decision"
    )
    # A new connection resets the switch: the stored value is not sent anymore.
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws2:
        assert json.loads(ws2.receive_text())["t"] == "lobby"
        ws2.send_json({"t": "resync"})
        full = json.loads(ws2.receive_text())
        assert full["t"] == "state"
        assert full.get("winchance") is None
        assert "winchance" not in (full.get("stats") or {})


def test_settings_winchance_validation(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "settings", "winchance": "yes"})
        assert json.loads(ws.receive_text())["t"] == "error"
        ws.send_json({"t": "settings", "winchance": True})  # no chain key: accepted
        ws.send_json({"t": "resync"})
        assert json.loads(ws.receive_text())["t"] == "lobby"  # no error in between


# --- 9. post-game review (product mode only, after game over) ---


def _tiny_review_launcher(forward):
    class _L(_TinyLauncher):
        def __init__(self) -> None:
            super().__init__(forward)
            seen: list[dict] = []
            self._seen = seen

            def value(batch):
                import numpy as _np

                self._seen.append({k: _np.array(v) for k, v in batch.items()})
                n = next(iter(batch.values())).shape[0]
                return _np.zeros(n, dtype=_np.float32)

            self.value = value
            self.value_seen = seen

        def base_logits(self, obs_list):
            return self.forward(obs_list)

    return _L()


def _play_tiny_to_end(ws, rng):
    states = 0
    while True:
        raw = ws.receive_text()
        msg = json.loads(raw)
        if msg.get("t") == "error":
            raise AssertionError(f"server error: {msg['text']}")
        if msg.get("t") in ("review_progress", "review", "review_frame"):
            continue  # a previous review's async messages: not part of this game
        assert msg.get("t") == "state"
        states += 1
        assert states < 20000
        if msg["result"] is not None:
            return msg
        if msg["prompt"] is not None:
            ws.send_json(
                {
                    "t": "choose",
                    "prompt": msg["prompt"]["id"],
                    "index": rng.randrange(len(msg["prompt"]["options"])),
                }
            )


def test_review_before_game_over_errors(tmp_path, engine):
    forward = _tiny_forward()
    launcher = _tiny_review_launcher(forward)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: launcher)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product")
        for _ in range(1000):  # drain to the first prompt (game is live, not over)
            m = json.loads(ws.receive_text())
            if m.get("prompt") is not None:
                break
        ws.send_json({"t": "review"})
        for _ in range(1000):
            m = json.loads(ws.receive_text())
            if m.get("t") == "error":
                break
            assert m.get("t") == "state", m.get("t")
        assert m["t"] == "error"


def test_review_random_mode_errors(tmp_path, engine):
    app = _make_app(tmp_path, engine)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="random")
        _play_to_end(ws, random.Random(0))
        ws.send_json({"t": "review"})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "Review needs the full bot"


def test_review_after_tiny_product_game(tmp_path, engine):
    from decklight.engine.env import PyEnv

    forward = _tiny_forward()
    launcher = _tiny_review_launcher(forward)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: launcher)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product", first="me")
        # Play a few human decisions then surrender: a finished (surrendered)
        # game reviews the same way as a full one, but stays fast on CPU.
        rng = random.Random(0)
        last = None
        human_moves = 0
        for _ in range(2000):
            m = json.loads(ws.receive_text())
            if m.get("t") in ("review_progress", "review", "review_frame"):
                continue
            assert m.get("t") == "state"
            if m["result"] is not None:
                last = m
                break
            if m["prompt"] is not None:
                ws.send_json(
                    {
                        "t": "choose",
                        "prompt": m["prompt"]["id"],
                        "index": rng.randrange(len(m["prompt"]["options"])),
                    }
                )
                human_moves += 1
                if human_moves >= 4:
                    ws.send_json({"t": "surrender"})
                    for _ in range(50):
                        m2 = json.loads(ws.receive_text())
                        if m2.get("t") == "state" and m2.get("result") is not None:
                            last = m2
                            break
                    break
        assert last is not None and last["result"] is not None
        n_multi = None
        ws.send_json({"t": "review"})
        review = None
        for _ in range(600):
            m = json.loads(ws.receive_text())
            if m.get("t") == "review_progress":
                assert m["done"] <= m["total"]
                continue
            if m.get("t") == "review":
                review = m
                break
            assert m.get("t") == "state", m.get("t")
        assert review is not None, "no review message"
        assert review["decisions"], "empty review"
        # one entry per multi-option human decision, in order.
        recs = [
            json.loads((p / "game.jsonl").read_text())
            for p in sorted((tmp_path / "runs").iterdir())
            if p.is_dir()
        ]
        assert len(recs) == 1 and "auto_passed" in recs[0]
        rec = recs[0]
        from decklight.decks import parse_ydk

        human, bot = parse_ydk(human_text), parse_ydk(bot_text)
        cfg = (
            DuelConfig(human, bot, seed=rec["seed"])
            if rec["human_seat"] == 0
            else DuelConfig(bot, human, seed=rec["seed"])
        )
        # Auto-passed windows are excluded from the review (k keeps the original decision number).
        auto = {int(x) for x in (rec.get("auto_passed") or [])}
        env = PyEnv(engine, cfg, auto_single=False)
        env.reset()
        idx = 0
        want_ks = []
        for ch in rec["choices"]:
            if env.done:
                break
            if env.player == rec["human_seat"] and len(env.opts) > 1:
                if (len(env.choices) + 1) not in auto:
                    want_ks.append(idx)
                idx += 1
            env.step(int(ch))
        assert len(review["decisions"]) == len(want_ks)
        assert [e["k"] for e in review["decisions"]] == want_ks
        # cached: a second request returns the same review at once.
        ws.send_json({"t": "review"})
        again = json.loads(ws.receive_text())
        assert again.get("t") == "review"
        assert again["decisions"] == review["decisions"]
        # the board snapshot for a decision (its own `k`, not the list index: auto windows are absent).
        k0 = review["decisions"][0]["k"]
        ws.send_json({"t": "review_frame", "k": k0})
        frame = json.loads(ws.receive_text())
        assert frame.get("t") == "review_frame" and frame.get("k") == k0
        assert "view" in frame and "options" in frame and "entry" in frame
        _check_state(
            {
                "t": "state",
                "view": frame["view"],
                "prompt": None,
                "log": [],
                "cues": [],
                "stats": last.get("stats"),
                "winchance": None,
                "thinking": None,
                "result": None,
            }
        )
        n_multi = len(want_ks)
        assert n_multi is not None


# --- 10. practice hints (step 4): top-3, practice-only gate ---


def _wait_prompt(ws, limit=2000):
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        assert m.get("t") == "state", m.get("t")
        if m["prompt"] is not None:
            return m
    raise AssertionError("no human prompt arrived")


def test_hint_practice_game(tmp_path, engine):
    """A practice-game hint returns <= 3 options with probabilities summing to <= 1."""
    forward = _tiny_forward()
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _TinyLauncher(forward))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
                "practice": True,
            }
        )
        first = _wait_prompt(ws)
        assert first.get("practice") is True
        ws.send_json({"t": "hint"})
        hm = json.loads(ws.receive_text())
        assert hm["t"] == "hint" and hm["prompt"] == first["prompt"]["id"]
        assert 1 <= len(hm["options"]) <= 3
        assert sum(o["p"] for o in hm["options"]) <= 1.0 + 1e-6
        for o in hm["options"]:
            assert set(o) >= {"index", "label", "p", "est"} and o["label"]
            assert 0 <= o["index"] < len(first["prompt"]["options"])


def test_hint_duel_mode_rejected(tmp_path, engine):
    """A duel-mode hint is rejected (hints are practice only)."""
    forward = _tiny_forward()
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _TinyLauncher(forward))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
            }
        )
        _wait_prompt(ws)
        ws.send_json({"t": "hint"})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "Hints are only in practice mode"


# --- 11. what-if from the review (step 4) ---


def test_whatif_before_review_errors(tmp_path, engine):
    forward = _tiny_forward()
    launcher = _tiny_review_launcher(forward)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: launcher)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product", first="me")
        rng = random.Random(0)
        last = None
        n_human = 0
        for _ in range(2000):
            m = json.loads(ws.receive_text())
            if m.get("t") in ("review_progress", "review", "review_frame"):
                continue
            assert m.get("t") == "state"
            if m["result"] is not None:
                last = m
                break
            if m["prompt"] is not None:
                ws.send_json(
                    {
                        "t": "choose",
                        "prompt": m["prompt"]["id"],
                        "index": rng.randrange(len(m["prompt"]["options"])),
                    }
                )
                n_human += 1
                if n_human >= 4:
                    ws.send_json({"t": "surrender"})
                    for _ in range(50):
                        m2 = json.loads(ws.receive_text())
                        if m2.get("t") == "state" and m2.get("result") is not None:
                            last = m2
                            break
                    break
        assert last is not None and last["result"] is not None
        ws.send_json({"t": "whatif", "k": 0, "option": 0})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "no review yet (send review first)"


def test_whatif_after_review_replays_prefix(tmp_path, engine):
    """What-if replays the prefix (board at k matches), then continues to a prompt
    as a new practice game carrying the what_if record field."""
    from decklight.analysis.review import collect_human_decisions
    from decklight.engine.env import PyEnv
    from decklight.web.view import build_view

    forward = _tiny_forward()
    launcher = _tiny_review_launcher(forward)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: launcher)
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product", first="me")
        rng = random.Random(0)
        last = None
        n_human = 0
        for _ in range(2000):
            m = json.loads(ws.receive_text())
            if m.get("t") in ("review_progress", "review", "review_frame"):
                continue
            assert m.get("t") == "state"
            if m["result"] is not None:
                last = m
                break
            if m["prompt"] is not None:
                ws.send_json(
                    {
                        "t": "choose",
                        "prompt": m["prompt"]["id"],
                        "index": rng.randrange(len(m["prompt"]["options"])),
                    }
                )
                n_human += 1
                if n_human >= 4:
                    ws.send_json({"t": "surrender"})
                    for _ in range(50):
                        m2 = json.loads(ws.receive_text())
                        if m2.get("t") == "state" and m2.get("result") is not None:
                            last = m2
                            break
                    break
        assert last is not None and last["result"] is not None
        ws.send_json({"t": "review"})
        review = None
        for _ in range(600):
            m = json.loads(ws.receive_text())
            if m.get("t") == "review_progress":
                continue
            if m.get("t") == "review":
                review = m
                break
        assert review is not None and review["decisions"]
        recs = [
            json.loads((p / "game.jsonl").read_text())
            for p in sorted((tmp_path / "runs").iterdir())
            if p.is_dir()
        ]
        assert len(recs) == 1
        rec = recs[0]
        from decklight.decks import parse_ydk

        human, bot = parse_ydk(human_text), parse_ydk(bot_text)
        cfg = (
            DuelConfig(human, bot, seed=rec["seed"])
            if rec["human_seat"] == 0
            else DuelConfig(bot, human, seed=rec["seed"])
        )
        dlist = collect_human_decisions(engine, cfg, rec)
        assert dlist, "no human decisions to branch from"
        k = 0
        prefix = [int(c) for c in dlist[k]["prefix"]]
        env0 = PyEnv(engine, cfg, auto_single=False)
        env0.reset()
        for c in prefix:
            env0.step(int(c))
        n_opts = len(env0.opts)
        assert n_opts > 1
        alt = (int(rec["choices"][len(prefix)]) + 1) % n_opts
        # The boards after the shared prefix match (host replay vs the same
        # replay the what-if game starts from).
        want_view = build_view(env0, int(rec["human_seat"]))
        ws.send_json({"t": "whatif", "k": k, "option": alt})
        branched = None
        for _ in range(3000):
            m = json.loads(ws.receive_text())
            if m.get("t") in ("review_progress", "review", "review_frame"):
                continue
            assert m.get("t") == "state", m.get("t")
            if m.get("what_if") is not None:
                branched = m
                if m["prompt"] is not None:
                    break
            elif branched is not None and m["prompt"] is not None:
                branched = m
                break
        assert branched is not None, "no what-if game started"
        assert branched.get("practice") is True
        assert branched.get("what_if", {}).get("k") == k
        assert branched.get("what_if", {}).get("option") == alt
        assert branched["prompt"] is not None, "the what-if game did not reach a prompt"
        # Prefix equality at the mechanism level: the same host replay the
        # server runs reaches the same board (build_view compares equal).
        env1 = PyEnv(engine, cfg, auto_single=False)
        env1.reset()
        for c in prefix:
            env1.step(int(c))
        assert build_view(env1, int(rec["human_seat"])) == want_view
        # The branch is a new practice game on its own: surrender writes a record.
        ws.send_json({"t": "surrender"})
        end = None
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m.get("t") == "state" and m.get("result") is not None:
                end = m
                break
        assert end is not None and end["result"] is not None
    all_recs = [
        json.loads((p / "game.jsonl").read_text())
        for p in sorted((tmp_path / "runs").iterdir())
        if p.is_dir()
    ]
    assert len(all_recs) == 2
    new = all_recs[-1]
    assert new["practice"] is True
    assert new["what_if"]["k"] == k and new["what_if"]["option"] == alt
    assert new["seed"] == rec["seed"]


# --- 12. undo in practice mode (step 5, item 9) ---


def _prompt_sig(m: dict) -> tuple:
    p = (m or {}).get("prompt") or {}
    opts = p.get("options") or []
    return (
        p.get("text"),
        [(o.get("label"), (o.get("card") or {}).get("code")) for o in opts],
    )


def _active_choice(m: dict) -> int:
    """A choice that keeps the turn going (not a pass / phase move), else 0."""
    idle = {"pass", "end_turn", "to_battle", "to_main2", "no", "cancel"}
    for o in m["prompt"]["options"]:
        if o.get("verb") not in idle:
            return int(o["index"])
    return 0


def test_undo_duel_mode_rejected(tmp_path, engine):
    """Undo is practice-only: a duel-mode game refuses it."""
    forward = _tiny_forward()
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _TinyLauncher(forward))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        _new_game(ws, human_text, bot_text, mode="product", first="me")
        _wait_prompt(ws)
        ws.send_json({"t": "undo"})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "Undo is only in practice mode"


def test_undo_before_any_decision_errors(tmp_path, engine):
    """A practice game with no human decision yet has nothing to undo."""
    forward = _tiny_forward()
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _TinyLauncher(forward))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
                "practice": True,
            }
        )
        first = _wait_prompt(ws)
        assert first.get("can_undo") is False
        ws.send_json({"t": "undo"})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "Nothing to undo"


def test_undo_rewinds_practice_game(tmp_path, engine):
    """Two human decisions; each undo re-presents the previous prompt, and the
    record carries undos=2."""
    forward = _tiny_forward()
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _TinyLauncher(forward))
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
                "practice": True,
            }
        )
        seen: list[dict] = []
        for _ in range(2):
            m = _wait_prompt(ws)
            assert m.get("practice") is True
            seen.append(m)
            ws.send_json({"t": "choose", "prompt": m["prompt"]["id"], "index": _active_choice(m)})
        third = _wait_prompt(ws)  # the prompt we will undo away from
        assert third.get("can_undo") is True

        # Undo 1: back to the 2nd decision's prompt.
        ws.send_json({"t": "undo"})
        u1 = _wait_prompt(ws)
        assert _prompt_sig(u1) == _prompt_sig(seen[1])
        assert u1["view"] == seen[1]["view"]
        assert u1.get("can_undo") is True

        # Undo 2: back to the 1st decision's prompt.
        ws.send_json({"t": "undo"})
        u2 = _wait_prompt(ws)
        assert _prompt_sig(u2) == _prompt_sig(seen[0])
        assert u2["view"] == seen[0]["view"]
        assert u2.get("can_undo") is False

        # Nothing left: a third undo is refused.
        ws.send_json({"t": "undo"})
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and err["text"] == "Nothing to undo"

        ws.send_json({"t": "surrender"})
        end = None
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m.get("t") == "state" and m.get("result") is not None:
                end = m
                break
        assert end is not None
    recs = [
        json.loads((p / "game.jsonl").read_text())
        for p in sorted((tmp_path / "runs").iterdir())
        if p.is_dir()
    ]
    assert len(recs) == 1
    assert recs[0]["practice"] is True
    assert recs[0]["undos"] == 2


# --- 13. puzzles (step 5, item 8) ---


def _puzzle_fixture(engine, tmp_path):
    """One mined puzzle as puzzles.json (monkeypatched path) + fake launcher parts."""
    from decklight.analysis.puzzles import mine_candidates

    # Use a fresh Engine for mining (like test_puzzles does) to avoid sharing
    # the session-scoped fixture while the server also uses it.
    from decklight.engine.duel import Engine as _E

    fresh = _E()
    import json as _J

    rec = _J.loads(Path("tests/fixtures/puzzle_game.jsonl").read_text().strip().splitlines()[0])
    cands, _ = mine_candidates(fresh, [rec])
    assert cands, "fixture yields no puzzle"
    p = cands[0]
    p["game_seed"] = p["seed"]
    p["ws_seed"] = p["seed"]
    p["verified"] = True
    pj = tmp_path / "puzzles.json"
    pj.write_text(json.dumps([p]))
    return p, pj


def _puzzle_fake_parts(engine, puzzle):
    """Decisions + bot choices for a puzzle (same as test_puzzles fake)."""
    from decklight.analysis.events import deck_path
    from decklight.decks import load_ydk as _ld

    decks = [_ld(deck_path(d)) for d in puzzle["decks"]]
    cfg = DuelConfig(decks[0], decks[1], seed=puzzle["seed"])
    env = PyEnv(engine, cfg, auto_single=False)
    env.reset()
    decisions, bot_choices = [], []
    n_prefix = len(puzzle["prefix"])
    for i, c in enumerate(puzzle["prefix"] + puzzle["solution"]):
        if env.done:
            break
        if len(env.opts) > 1:
            decisions.append({"player": int(env.player), "n_options": len(env.opts)})
            if i >= n_prefix and int(env.player) != int(puzzle["seat"]):
                bot_choices.append(int(c))
        env.step(int(c))
    return decisions, bot_choices


class _PuzzleFakeDriver:
    def __init__(self, decisions, bot_choices, prefix=(), bot_seat=0):
        self._decisions = list(decisions)
        self._bot = list(bot_choices)
        self._prefix = [int(c) for c in (prefix or ())]
        self._live: list[int] = []
        self._bot_seat = int(bot_seat)
        self.res = None

    def feed_human(self, indices):
        for i in indices:
            self._live.append(int(i))

    def decision(self, k, timeout=300):
        from decklight.edopro.product_bot import DriverError

        if k >= len(self._decisions):
            raise DriverError("fake game ended")
        return dict(self._decisions[k])

    def next_bot(self, timeout=None):
        from decklight.edopro.product_bot import DriverError

        if not self._bot:
            raise DriverError("no bot decision")
        c = int(self._bot.pop(0))
        self._live.append(c)
        return c

    def join(self, timeout=None):
        from types import SimpleNamespace

        # The recorded line wins for the human seat: mirror it as the product result
        # so DuelSession.finish's lockstep (choices + winner) passes.
        self.res = SimpleNamespace(
            choices=list(self._prefix) + list(self._live),
            winner=1 - self._bot_seat,
            truncated=False,
        )

    def close(self):
        return None


class _PuzzleFakeLauncher:
    def __init__(self, decisions, bot_choices):
        self._dec = decisions
        self._bot = bot_choices

    def start_duel(self, engine, config, bot_seat, game_seed=0, ws_seed=0, prefix=(), prefix_decisions=None):
        return _PuzzleFakeDriver(self._dec, list(self._bot), prefix=prefix, bot_seat=bot_seat)

    def record_info(self, seed):
        return {"ckpt": "puzzle-fake", "fast": True, "game_seed": seed}


def _wait_state(ws, want_prompt=True, limit=2000):
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        assert m.get("t") == "state", m.get("t")
        if (m.get("prompt") is not None) == want_prompt or not want_prompt:
            if want_prompt and m.get("prompt") is None:
                continue
            return m
    raise AssertionError("no matching state arrived")


def test_puzzles_list_from_fixture(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    p, pj = _puzzle_fixture(engine, tmp_path)
    monkeypatch.setattr(S, "PUZZLES_PATH", pj)
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "puzzles"})
        m = json.loads(ws.receive_text())
        assert m["t"] == "puzzles" and len(m["items"]) == 1
        it = m["items"][0]
        assert it["id"] == p["id"]
        assert it["turn"] == p["turn"] and it["difficulty"] == p["difficulty"]
        assert it["goal"] == p["goal"] and it["n_plays"] == p["n_plays"]
        assert len(it["decks"]) == 2 and all(isinstance(d, str) and d for d in it["decks"])


def test_puzzles_missing_file_empty(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    monkeypatch.setattr(S, "PUZZLES_PATH", tmp_path / "no-such.json")
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "puzzles"})
        m = json.loads(ws.receive_text())
        assert m == {"t": "puzzles", "items": []}


def _solver_multi(engine, puzzle):
    from decklight.analysis.events import deck_path
    from decklight.decks import load_ydk as _ld

    decks = [_ld(deck_path(d)) for d in puzzle["decks"]]
    cfg = DuelConfig(decks[0], decks[1], seed=puzzle["seed"])
    env = PyEnv(engine, cfg, auto_single=False)
    env.reset()
    for c in puzzle["prefix"]:
        env.step(int(c))
    out = []
    for c in puzzle["solution"]:
        if env.done:
            break
        if len(env.opts) > 1 and int(env.player) == int(puzzle["seat"]):
            out.append(int(c))
        env.step(int(c))
    return out


def test_puzzle_solved_flow(tmp_path, engine, monkeypatch):
    """Puzzle start board + feeding the recorded line ends solved (direct Server API).

    Uses the websocket for the puzzles list (covered above) but drives the
    puzzle itself without TestClient (which deadlocks on on_puzzle under pytest;
    the live flow is exercised manually and via web_e2e). Board equality, solved
    status and the practice record with puzzle_result are still checked.
    """
    import asyncio
    import tempfile

    import decklight.web.server as S
    from decklight.engine.duel import Engine as _E
    from decklight.web.view import build_view

    fresh = _E()
    tmpdir = Path(tempfile.mkdtemp())
    p, pj = _puzzle_fixture(fresh, tmpdir)
    S.PUZZLES_PATH = pj
    decisions, bot_choices = _puzzle_fake_parts(fresh, p)

    async def run():
        srv = S.Server(
            token=TOKEN,
            engine=fresh,
            make_opponent=lambda mode: _PuzzleFakeLauncher(decisions, list(bot_choices)),
            record_root=tmpdir / "runs",
            pics_dir=tmpdir / "pics",
        )

        class _Ws:
            def __init__(self):
                self.sent: list[dict] = []

            async def send_json(self, msg):
                self.sent.append(msg)

        srv.ws = _Ws()
        await srv.on_puzzle({"t": "puzzle", "id": p["id"]})
        # on_puzzle starts advance in the background; wait for the first human prompt.
        # (advance settles singletons and sends the prompt state.)
        for _ in range(200):
            await asyncio.sleep(0.05)
            if srv.session is not None and srv.session.need_human:
                break
        assert srv.session is not None and srv.session.need_human
        assert srv.practice is True
        assert (srv.puzzle or {}).get("id") == p["id"]
        # Board equals the board after replaying the prefix.
        from decklight.analysis.events import deck_path
        from decklight.decks import load_ydk as _ld

        decks = [_ld(deck_path(d)) for d in p["decks"]]
        cfg = DuelConfig(decks[0], decks[1], seed=p["seed"])
        env0 = PyEnv(fresh, cfg, auto_single=False)
        env0.reset()
        for c in p["prefix"]:
            env0.step(int(c))
        st = srv.state_message()
        assert st["view"] == build_view(env0, int(p["seat"]))
        # Feed the recorded line exactly like verify_puzzle does (paired human/bot).
        s = srv.session
        # Cancel the background advance: we drive the session manually here.
        srv.gen += 1
        try:
            if srv._adv is not None:
                await asyncio.wait_for(asyncio.shield(srv._adv), timeout=5)
        except Exception:  # noqa: BLE001, S110 -- advance may already be done/cancelled
            pass
        sol = [int(c) for c in p["solution"]]
        actors = [int(a) for a in p["actors"]]
        seat = int(p["seat"])
        start_turn = int(p["turn"])
        for c, a in zip(sol, actors, strict=True):
            if s.done:
                break
            assert int(s.env.duel.turn) == start_turn, "turn advanced before the win"
            assert int(s.env.player) == int(a)
            n = len(s.env.opts)
            if n > 1 and int(s.env.player) == seat:
                s.step_human(int(c))
            elif n > 1:
                s.step_bot()
                assert int(s.env.choices[-1]) == int(c), "bot diverged from the record"
            else:
                s.env.step(int(c))
        assert s.done and s.env.winner == seat and int(s.env.duel.turn) == start_turn
        await srv._finish(s, "")
        end = srv.state_message(full_log=True)
        assert end["result"]["winner"] == "you"
        assert (end.get("puzzle") or {}).get("status") == "solved"
        try:
            s.close()
        except Exception:  # noqa: BLE001, S110
            pass
        return srv

    asyncio.run(run())
    recs = [
        json.loads((q / "game.jsonl").read_text()) for q in sorted((tmpdir / "runs").iterdir()) if q.is_dir()
    ]
    assert len(recs) == 1 and recs[0]["practice"] is True
    assert recs[0]["puzzle"] == {"id": p["id"]} and recs[0]["puzzle_result"] == "solved"


def test_puzzle_failed_on_turn_pass(tmp_path, engine, monkeypatch):
    """Ending the turn without winning fails the puzzle and stops the game."""
    import asyncio
    import tempfile

    import decklight.web.server as S
    from decklight.engine.duel import Engine as _E

    fresh = _E()
    tmpdir = Path(tempfile.mkdtemp())
    p, pj = _puzzle_fixture(fresh, tmpdir)
    S.PUZZLES_PATH = pj
    decisions, bot_choices = _puzzle_fake_parts(fresh, p)

    async def run():
        srv = S.Server(
            token=TOKEN,
            engine=fresh,
            make_opponent=lambda mode: _PuzzleFakeLauncher(decisions, list(bot_choices)),
            record_root=tmpdir / "runs",
            pics_dir=tmpdir / "pics",
        )

        class _Ws:
            def __init__(self):
                self.sent: list[dict] = []

            async def send_json(self, msg):
                self.sent.append(msg)

        srv.ws = _Ws()
        await srv.on_puzzle({"t": "puzzle", "id": p["id"]})
        for _ in range(200):
            await asyncio.sleep(0.05)
            if srv.session is not None and srv.session.need_human:
                break
        assert srv.session is not None and srv.session.need_human
        st = srv.state_message()
        prompt = st.get("prompt")
        assert prompt is not None
        # End the turn instead of playing the winning line. Step the host env
        # directly (bypassing the driver feed): the fake driver's canned decisions
        # follow the recorded winning line, while a real product driver would follow
        # the deviated line live. Bypassing keeps host/product in sync for the fail
        # path, which only needs the turn to pass (then _fail_puzzle abandons).
        idx = next(o["index"] for o in prompt["options"] if o.get("verb") in ("end_turn", "to_end"))
        srv.session.env.step(int(idx))
        srv.human_decisions.append(len(srv.session.env.choices) - 1)
        # Pump singletons and human passes directly until the turn passes.
        for _ in range(500):
            s = srv.session
            if srv.finished or s.done:
                break
            if srv._puzzle_failed(s):
                break
            # Settle singletons directly (no driver feed for singletons).
            while not s.done and len(s.env.opts) == 1:
                s.env.step(0)
                if srv._puzzle_failed(s):
                    break
            if s.done or srv._puzzle_failed(s):
                break
            if s.need_human and int(s.env.player) == int(s.human_seat):
                # Prefer passing/ending the turn.
                pick = 0
                for o in s.env.opts:
                    try:
                        nm = o.kind.name
                    except Exception:  # noqa: BLE001
                        nm = str(getattr(o.kind, "name", ""))
                    if nm in ("PASS", "TO_END", "TO_BATTLE", "TO_MAIN2", "NO", "CANCEL", "FINISH"):
                        pick = int(list(s.env.opts).index(o))
                        break
                s.env.step(int(pick))
                srv.human_decisions.append(len(s.env.choices) - 1)
            elif not s.done and not s.need_human:
                # Bot moves: step directly (the fake driver is only for the winning line).
                # For the fail path the bot's exact reply does not matter, only that the
                # turn passes without a win.
                if len(s.env.opts) > 1:
                    s.env.step(0)
                else:
                    s.env.step(0)
            else:
                break
        # The turn must have passed (or the game ended) without a win -> fail the puzzle.
        if not srv.finished and srv._puzzle_failed(srv.session):
            await srv._fail_puzzle(srv.session)
        end = srv.state_message(full_log=True)
        assert (end.get("puzzle") or {}).get("status") == "failed"
        return srv

    srv = asyncio.run(run())
    assert srv is not None
    recs = [
        json.loads((q / "game.jsonl").read_text()) for q in sorted((tmpdir / "runs").iterdir()) if q.is_dir()
    ]
    assert len(recs) == 1 and recs[0].get("puzzle_result") == "failed"


def test_puzzle_solution_frames(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    p, pj = _puzzle_fixture(engine, tmp_path)
    monkeypatch.setattr(S, "PUZZLES_PATH", pj)
    decisions, bot_choices = _puzzle_fake_parts(engine, p)
    app = _make_app(tmp_path, engine, mode_factory=lambda mode: _PuzzleFakeLauncher(decisions, bot_choices))
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "puzzle_solution", "id": p["id"]})
        m = json.loads(ws.receive_text())
        assert m["t"] == "puzzle_solution" and m["id"] == p["id"]
        assert len(m["frames"]) == len(p["solution"]) + 1 or len(m["frames"]) > 2
        assert m["frames"][-1].get("result") is not None


# --- 14. opponent deck primers (step 5, item 7) ---


def _primer_fixture(tmp_path):
    """A one-deck primers store keyed by a real pool deck (blue-eyes)."""
    from decklight.analysis import primer as P
    from decklight.analysis.events import deck_path
    from decklight.decks import load_ydk

    bot = load_ydk(deck_path("blue-eyes"))
    h = P.hash_of(bot)
    code = int(bot.main[0])
    entry = {
        "hash": h,
        "files": ["blue-eyes"],
        "main_size": len(bot.main),
        "extra_size": len(bot.extra),
        "games": 24,
        "win_rate": 0.58,
        "went_first_games": 12,
        "went_first_win_rate": 0.66,
        "archetype": "Blue-Eyes",
        "key_cards": [
            {"code": code, "name": "Blue-Eyes White Dragon", "games": 20, "per_game": 0.833},
            {"code": int(bot.main[1]), "name": "Sage with Eyes of Blue", "games": 12, "per_game": 0.5},
        ],
        "openers": [
            {
                "plays": [code, int(bot.main[1])],
                "names": ["Blue-Eyes White Dragon", "Sage with Eyes of Blue"],
                "games": 6,
                "share": 0.25,
            },
        ],
        "first_plays": [
            {"code": code, "name": "Blue-Eyes White Dragon", "games": 8, "share": 0.5},
            {"code": int(bot.main[1]), "name": "Sage with Eyes of Blue", "games": 4, "share": 0.25},
        ],
        "first_n": 16,
        "chokepoints": [
            {
                "code": code,
                "name": "Blue-Eyes White Dragon",
                "responses": 7,
                "negated": 4,
                "response_rate": 0.29,
            },
        ],
        "hand_traps_seen": [
            {
                "code": code,
                "name": "Blue-Eyes White Dragon",
                "times": 4,
                "answered": [{"code": int(bot.main[1]), "name": "Sage with Eyes of Blue", "times": 3}],
            },
        ],
    }
    store = {"decks": {h: entry}, "negated_by": {str(code): {str(code): 5}}}
    pj = tmp_path / "primers.json"
    pj.write_text(json.dumps(store))
    return bot, h, pj, code


def _recv_type(ws, kind: str, limit: int = 400) -> dict:
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        if m.get("t") == kind:
            return m
    raise AssertionError(f"no {kind!r} message arrived")


def test_primer_lobby(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    _bot, _h, pj, code = _primer_fixture(tmp_path)
    monkeypatch.setattr(S, "PRIMERS_PATH", pj)
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "primer", "deck": "blue-eyes", "my_deck": "blue-eyes"})
        m = _recv_type(ws, "primer")
        assert m["deck"] == "Blue Eyes"
        p = m["primer"]
        assert p is not None
        assert p["archetype"] == "Blue-Eyes" and p["games"] == 24
        assert p["key_cards"] and p["key_cards"][0]["code"] == code
        assert p["first_plays"] and "openers" not in p  # first-play frequencies replaced the 3-play lines
        assert p["first_n"] == 16
        assert "chokepoints" not in p  # hidden: did not validate held-out
        assert p["your_answers"], "the human deck's matching card must be listed"
        assert p["your_answers"][0]["code"] == code
        # Trimmed for the sheet: no files and no bot-vs-bot win rates.
        assert "files" not in p and "win_rate" not in p and "went_first_win_rate" not in p


def test_primer_thin_and_missing(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    _bot, _h, pj, _code = _primer_fixture(tmp_path)
    monkeypatch.setattr(S, "PRIMERS_PATH", pj)
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "primer", "deck": "branded", "my_deck": "blue-eyes"})
        m = _recv_type(ws, "primer")
        assert m["primer"] is None
    monkeypatch.setattr(S, "PRIMERS_PATH", tmp_path / "no-such.json")
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()
        ws.send_json({"t": "primer", "deck": "blue-eyes", "my_deck": "blue-eyes"})
        m = _recv_type(ws, "primer")
        assert m["t"] == "primer" and m["primer"] is None


def test_primer_trim_passes_impact_fields():
    import decklight.web.server as S

    p = {
        "archetype": "X",
        "games": 10,
        "key_cards": [
            {"code": 1, "name": "A", "games": 5, "per_game": 0.5, "impact": 6.2, "per_play": 12.4},
        ],
        "openers": [{"plays": [1], "names": ["A"], "games": 3, "w_after": 55.0}],
        "first_plays": [{"code": 1, "name": "A", "games": 3, "share": 0.3}],
        "first_n": 10,
        "chokepoints": [
            {
                "code": 1,
                "name": "A",
                "responses": 4,
                "negated": 1,
                "answered": 3,
                "cost": 6.2,
                "per_answer": 12.4,
            },
        ],
        "your_answers": [
            {
                "code": 2,
                "name": "B",
                "gain": 3.1,
                "hits": [{"code": 1, "name": "A", "times": 2, "gain": 6.2}],
            },
        ],
    }
    t = S.Server._trim_primer(p)
    assert t["key_cards"][0]["impact"] == 6.2 and t["key_cards"][0]["per_play"] == 12.4
    assert t["key_cards"][0]["per_game"] == 0.5
    assert t["first_plays"] == [{"code": 1, "name": "A", "games": 3, "share": 0.3}]
    assert t["first_n"] == 10
    assert "openers" not in t
    # Chokepoints and answer gains are dropped (neither validated held-out; user chose to hide them).
    assert "chokepoints" not in t
    assert "gain" not in t["your_answers"][0] and "gain" not in t["your_answers"][0]["hits"][0]
    # Without impact fields the trim keeps today's shape exactly.
    p2 = {
        "archetype": "X",
        "games": 10,
        "key_cards": [{"code": 1, "name": "A", "games": 5, "per_game": 0.5}],
        "openers": [{"plays": [1], "names": ["A"], "games": 3}],
        "first_plays": [{"code": 1, "name": "A", "games": 3, "share": 0.3}],
        "first_n": 10,
        "chokepoints": [{"code": 1, "name": "A", "responses": 4, "negated": 1}],
        "your_answers": [{"code": 2, "name": "B", "hits": [{"code": 1, "name": "A", "times": 2}]}],
    }
    t2 = S.Server._trim_primer(p2)
    assert set(t2["key_cards"][0]) == {"code", "name", "games", "per_game"}
    assert set(t2["first_plays"][0]) == {"code", "name", "games", "share"}
    assert t2["first_n"] == 10
    assert "openers" not in t2
    assert "chokepoints" not in t2
    assert set(t2["your_answers"][0]["hits"][0]) == {"code", "name", "times"}
    # An old store entry without first_plays gives an empty list.
    p3 = {
        "archetype": "X",
        "games": 10,
        "key_cards": [{"code": 1, "name": "A", "games": 5, "per_game": 0.5}],
        "openers": [{"plays": [1], "names": ["A"], "games": 3}],
        "your_answers": [],
    }
    t3 = S.Server._trim_primer(p3)
    assert t3["first_plays"] == []
    assert t3["first_n"] == 0
    assert "openers" not in t3
    assert S.Server._trim_primer(None) is None


def test_primer_in_game_uses_current_decks(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    _bot, _h, pj, _code = _primer_fixture(tmp_path)
    monkeypatch.setattr(S, "PRIMERS_PATH", pj)
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json(
            {
                "t": "new_game",
                "deck": "blue-eyes",
                "bot_deck": "blue-eyes",
                "first": "me",
                "mode": "random",
            }
        )
        ws.send_json({"t": "primer"})
        m = _recv_type(ws, "primer")
        assert m["deck"] == "Blue Eyes"
        assert m["primer"] is not None and m["primer"]["key_cards"]


# --- 12. deck study on demand (similar-list note + "Study this deck") ---


def _swapped_paste() -> str:
    """A legal pasted deck no shipped primer knows (one card swapped)."""
    from decklight.decks import parse_ydk

    human = (FIXTURES / "BlueEyes.ydk").read_text()
    other = parse_ydk((FIXTURES / "Branded.ydk").read_text())
    lines = human.splitlines()
    main_idx = next(i for i, line in enumerate(lines) if line.strip() == "#main")
    extra_idx = next(i for i, line in enumerate(lines) if line.strip() == "#extra")
    body = [line for line in lines[main_idx + 1 : extra_idx] if line.strip().isdigit()]
    body[0] = str(other.main[0])
    tail = [line for line in lines[extra_idx + 1 :] if line.strip().isdigit()]
    return "#main\n" + "\n".join(body) + "\n#extra\n" + "\n".join(tail)


class _FakeStudyStdout:
    def __init__(self, lines: list[str]) -> None:
        self._lines = [line.encode() + b"\n" for line in lines]

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""


class _FakeStudyProc:
    """An asyncio-subprocess stand-in feeding canned STUDY lines."""

    def __init__(self, lines: list[str], rc: int = 0) -> None:
        self.stdout = _FakeStudyStdout(lines)
        self._rc = rc
        self.returncode: int | None = None
        self.killed = False

    async def wait(self) -> int:
        self.returncode = self._rc
        return self._rc

    def kill(self) -> None:
        self.killed = True


STUDY_LINES = [
    "STUDY games 12/32",
    "STUDY games 32/32",
    "STUDY phase games done",
    "STUDY scored 20/32",
    "STUDY done",
]


def test_study_spawns_worker_and_reports_progress(tmp_path, engine, monkeypatch):
    import asyncio as _asyncio

    import decklight.web.server as S

    app = _make_app(tmp_path, engine)
    srv = app.state.server
    monkeypatch.setattr(S.Server, "get_primers", lambda self: {"decks": {}, "negated_by": {}})
    srv._primers_cache = {"decks": {}, "negated_by": {}}
    spawned: list = []

    async def fake_exec(*args, **kwargs):
        assert "scripts/data/study_deck.py" in list(args)
        proc = _FakeStudyProc(STUDY_LINES)
        spawned.append((args, kwargs))
        return proc

    monkeypatch.setattr(_asyncio, "create_subprocess_exec", fake_exec)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "study", "deck": {"ydk": _swapped_paste()}})
        got = []
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m.get("t") != "study_status":
                continue
            got.append(m)
            if m.get("phase") == "done":
                break
        assert [(m.get("phase"), m.get("done"), m.get("total")) for m in got] == [
            ("games", 12, 32),
            ("games", 32, 32),
            ("games", 32, 32),
            ("scoring", 20, 32),
            ("done", 32, 32),
        ]
        assert spawned, "the worker was never spawned"
        assert srv._primers_cache is None, "the primer cache was not dropped"


def test_study_busy_while_running(tmp_path, engine):
    from types import SimpleNamespace

    app = _make_app(tmp_path, engine)
    srv = app.state.server
    srv._study_proc = SimpleNamespace(returncode=None)
    try:
        with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
            ws.receive_text()  # lobby
            ws.send_json({"t": "study", "deck": {"ydk": _swapped_paste()}})
            m = _recv_type(ws, "study_status")
            assert m.get("busy") is True
    finally:
        srv._study_proc = None


def test_study_already_shipped_errors(tmp_path, engine):
    import decklight.web.server as S
    from decklight.analysis import primer as P
    from decklight.decks import load_ydk

    app = _make_app(tmp_path, engine)
    srv = app.state.server
    store = srv.get_primers()
    deck_id = None
    for _group, d in S.DECK_DIRS:
        if deck_id is not None:
            break
        for p in sorted(d.glob("*.ydk")):
            h = P.hash_of(load_ydk(p))
            e = store.get("decks", {}).get(h)
            if e is not None and e.get("games", 0) >= P.MIN_GAMES:
                deck_id = p.stem
                break
    assert deck_id is not None, "no shipped primer matches a pool/newcards deck"
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "study", "deck": deck_id})
        m = _recv_type(ws, "error")
        assert "already studied" in m["text"]


def test_primer_can_study_unknown(tmp_path, engine, monkeypatch):
    import decklight.web.server as S

    monkeypatch.setattr(S.Server, "get_primers", lambda self: {"decks": {}, "negated_by": {}})
    app = _make_app(tmp_path, engine)
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        ws.receive_text()  # lobby
        ws.send_json({"t": "primer", "deck": {"ydk": _swapped_paste()}, "my_deck": {"ydk": _swapped_paste()}})
        m = _recv_type(ws, "primer")
        assert m["primer"] is None
        assert m.get("can_study") is True


# --- 12. decklight's model (base / fine-tune) ---


def _write_lobby_tune(root: Path, name: str, deck_text: str, hours: float) -> Path:
    d = root / name
    (d / "policy").mkdir(parents=True)
    (d / "value").mkdir(parents=True)
    (d / "policy" / "best.pt").write_bytes(b"")
    (d / "value" / "best.pt").write_bytes(b"")
    lst = root / "lists" / f"{name}.ydk"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text(deck_text)
    (d / "FINETUNE.json").write_text(json.dumps({"deck": str(lst), "hours": hours}))
    return d


def _model_app(tmp_path, engine, tunes):
    """App with an isolated models dir; stub opponent records (mode, model entry)."""
    from decklight.web.server import create_app

    md = tmp_path / "models"
    for name, text, hours in tunes:
        _write_lobby_tune(md, name, text, hours)
    calls = []

    def make_opponent(mode, model=None):
        calls.append((mode, model))
        return RandomBot(1234)

    app = create_app(
        token=TOKEN,
        engine=engine,
        make_opponent=make_opponent,
        record_root=tmp_path / "runs",
        pics_dir=tmp_path / "pics",
        models_dirs=[md],
    )
    return app, calls, md


def test_new_game_unknown_model_errors(tmp_path, engine):
    branded = (Path("decks/pool/branded.ydk")).read_text()
    app, _calls, _md = _model_app(tmp_path, engine, [("ft-a", branded, 0.8)])
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        lobby = json.loads(ws.receive_text())
        assert lobby["t"] == "lobby" and lobby["models"][0]["id"] == "base"
        assert all("ckpt" not in m and "value" not in m for m in lobby["models"])
        assert lobby["model_default"] == "base"
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
                "model": "nope",
            }
        )
        err = json.loads(ws.receive_text())
        assert err["t"] == "error" and "unknown model" in err["text"]
        ws.send_json({"t": "resync"})
        assert json.loads(ws.receive_text())["t"] == "lobby"  # the old game is kept (none)


def test_new_game_valid_model_uses_entry_paths(tmp_path, engine):
    branded = (Path("decks/pool/branded.ydk")).read_text()
    app, calls, md = _model_app(tmp_path, engine, [("ft-a", branded, 0.8)])
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        lobby = json.loads(ws.receive_text())
        tune = next(m for m in lobby["models"] if m["kind"] == "finetune")
        assert tune["deck_id"] == "branded"
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "product",
                "model": tune["id"],
            }
        )
        first = _wait_prompt(ws)
        assert first["model_label"] == tune["label"]
        assert len(calls) == 1 and calls[0][0] == "product"
        entry = calls[0][1]
        assert Path(entry["ckpt"]) == md / "ft-a" / "policy" / "best.pt"
        assert Path(entry["value"]) == md / "ft-a" / "value" / "best.pt"
        ws.send_json({"t": "surrender"})
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m.get("result") is not None:
                break
        assert m["result"] == {"winner": "bot", "reason": "surrender"}
    recs = [
        json.loads((p / "game.jsonl").read_text())
        for p in sorted((tmp_path / "runs").iterdir())
        if p.is_dir()
    ]
    assert len(recs) == 1
    assert recs[0]["model"]["id"] == tune["id"]
    assert recs[0]["model"]["label"] == tune["label"]


def test_new_game_random_ignores_model(tmp_path, engine):
    branded = (Path("decks/pool/branded.ydk")).read_text()
    app, _calls, _md = _model_app(tmp_path, engine, [("ft-a", branded, 0.8)])
    human_text = (FIXTURES / "BlueEyes.ydk").read_text()
    bot_text = (FIXTURES / "Branded.ydk").read_text()
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        lobby = json.loads(ws.receive_text())
        tune = next(m for m in lobby["models"] if m["kind"] == "finetune")
        ws.send_json(
            {
                "t": "new_game",
                "deck": {"ydk": human_text},
                "bot_deck": {"ydk": bot_text},
                "first": "me",
                "mode": "random",
                "model": tune["id"],
            }
        )
        first = _wait_prompt(ws)
        assert first["model_label"] == "Base model"


def _stream_transcript(tmp_path, engine, seed: int) -> list[dict]:
    """One game against StreamBot with a fixed duel seed, the client also on a splitmix stream: every frame."""
    from decklight.edopro.bot import StreamBot

    app = create_app(
        token=TOKEN,
        engine=engine,
        make_opponent=lambda mode: StreamBot(seed),
        record_root=tmp_path / "runs",
        pics_dir=tmp_path / "pics",
        fixed_seed=seed,
    )
    me = StreamBot(seed ^ 0xA5A5)
    frames: list[dict] = []
    with _client(app).websocket_connect(f"/ws?t={TOKEN}") as ws:
        frames.append(json.loads(ws.receive_text()))
        _new_game(
            ws, (FIXTURES / "BlueEyes.ydk").read_text(), (FIXTURES / "Branded.ydk").read_text(), first="me"
        )
        while True:
            msg = json.loads(ws.receive_text())
            assert msg.get("t") != "error", msg
            if msg.get("thinking") is not None:  # timer-driven ticker frames are not part of the transcript
                continue
            frames.append(msg)
            assert len(frames) < 20000, "game did not finish"
            if msg.get("result") is not None:
                return frames
            if msg.get("prompt") is not None:
                n = len(msg["prompt"]["options"])
                ws.send_json({"t": "choose", "prompt": msg["prompt"]["id"], "index": me._next() % n})


@pytest.mark.slow  # 65 s under -n 4 (2026-11-25): run with -m slow
def test_fixed_seed_transcript_is_deterministic(tmp_path, engine):
    """A2c parity gate precondition: the same seed + opponent + client stream gives the same frames, twice."""
    a = _stream_transcript(tmp_path / "a", engine, 77)
    b = _stream_transcript(tmp_path / "b", engine, 77)
    assert len(a) > 20 and a[-1]["result"] is not None
    assert a == b
    c = _stream_transcript(tmp_path / "c", engine, 78)
    assert c != a  # the seed reaches the duel
