"""Spectator replay frames for video rendering (game_video.py).

`replay_frames` replays a recorded game's choices through `PyEnv` (mirroring
`PyEnv.replay` exactly) and emits one client-shaped state frame per choice plus
a final board frame — the same dicts the live server's `state_message` sends,
with `prompt` always None and a `caption` (who decided + the chosen option's
label) in its place. Seat 0 is shown at the bottom; both hands are visible
(`build_view(..., reveal_all=True)`).
"""

from __future__ import annotations

from collections.abc import Sequence

from decklight.engine.duel import DuelConfig, Engine
from decklight.engine.env import PyEnv
from decklight.web.cues import build_cues
from decklight.web.stats import DuelStats
from decklight.web.view import attach, build_events, build_prompt, build_view, english

# Narration-free log kinds in a video: the caption bar already says which
# card was chosen / which position was picked, so these add nothing.
_DROP_LOG_KINDS = {"select", "position"}


def _replay_log(env: PyEnv, since: int) -> list[dict]:
    return [e for e in build_events(env, 0, since=since)
            if (e.get("kind") or "").lower() not in _DROP_LOG_KINDS]


def _fallback_english(env: PyEnv, seat: int, index: int) -> dict:
    """A non-empty label plus its `{msg, args}` when there is no multi-option prompt (singletons)."""
    fallback = english(f"Option {index}", "view.label.option_fallback", {"index": index})
    try:
        opt = env.opts[index]
    except (IndexError, AttributeError):
        return fallback
    try:
        from decklight.web.view import _effect, _label_english, _prompt_kind, _ref_card, _where

        card = _ref_card(env, seat, opt.card)
        where = _where(opt.card, seat)
        # The pending message still names the prompt kind when there is no multi-option prompt.
        dec = env.pending_decision()
        prompt_kind = _prompt_kind(dec.msg) if dec is not None else None
        label = _label_english(opt, card, where, _effect(opt), seat, env.player, prompt_kind)
        if label["text"]:
            return label
        kind = opt.kind.name.lower()
        if kind:
            return english(kind.upper(), "view.label.kind_upper", {"kind": kind})
        return label
    except Exception:  # noqa: BLE001 -- never break a replay on a label
        return fallback


def _fallback_label(env: PyEnv, seat: int, index: int) -> str:
    return _fallback_english(env, seat, index)["text"]


def replay_frames(
    engine: Engine,
    cfg: DuelConfig,
    choices: Sequence[int],
    names: tuple[str, str] = ("Player 1", "Player 2"),
    *,
    expect_winner: int | None = None,
    auto_single: bool = True,
    surrendered: bool = False,
) -> list[dict]:
    """Replay `choices` and return `len(choices)+1` spectator frames.

    A duel won in-engine must end `env.done` with the recorded winner;
    a surrendered record (`surrendered=True`) ends the choices before the
    in-engine duel is over, so the final frame takes the recorded winner
    with reason "surrender" (the web server records surrenders the same way).

    Raises `RuntimeError` when the replay does not reproduce the record.
    """
    n0, n1 = names
    env = PyEnv(engine, cfg, auto_single=auto_single)
    env.reset()
    frames: list[dict] = []
    stats = DuelStats(0, lp0=getattr(cfg, "lp", 8000))
    prev_len = 0
    prev_trace = 0
    for k, idx in enumerate(choices):
        if env.done:
            raise RuntimeError(f"replay ended early at step {k} of {len(choices)}")
        seat = env.player
        prompt = build_prompt(env, seat, k)
        label = ""
        label_msg = None
        if prompt is not None:
            for o in prompt["options"]:
                if o["index"] == int(idx):
                    label = o["label"]
                    if o.get("msg") is not None:
                        label_msg = {"text": label, "msg": o["msg"], "args": o.get("args") or {}}
                    break
        if not label:
            message = _fallback_english(env, seat, int(idx))
            label = message["text"]
            if message.get("msg") is not None:
                label_msg = message
        view = build_view(env, 0, reveal_all=True)
        log = _replay_log(env, prev_len)
        cues, _ = build_cues(env, 0, since=prev_trace, reveal_all=True)
        stats.feed_cues(cues)
        stats.note_view(view)
        frame: dict = {
            "t": "state",
            "view": view,
            "prompt": None,
            "log": log,
            "cues": cues,
            "stats": stats.stats_message(),
            "thinking": None,
            "result": None,
            # Frame 0 is the title card: no caption bar over it. The first
            # decision's caption is still listed in the .frames.txt index.
            "caption": None if k == 0 else attach({"actor": names[seat], "text": label}, label_msg or {}),
            "names": [n0, n1],
        }
        if k == 0:
            frame["title"] = english(f"{n0} vs {n1} · seed {cfg.seed} · decklight",
                                     "view.title.replay",
                                     {"you": n0, "them": n1, "seed": int(cfg.seed)})
        frames.append(frame)
        prev_len = len(env.history)
        prev_trace = len(env.duel.trace)
        env.step(int(idx))
    if env.done:
        if expect_winner is not None and env.winner != expect_winner:
            raise RuntimeError(
                f"replay winner {env.winner} != record winner {expect_winner}"
            )
        winner, reason = env.winner, "win"
    elif surrendered and expect_winner is not None:
        winner, reason = expect_winner, "surrender"
    else:
        raise RuntimeError(
            f"replay of {len(choices)} choices did not finish the duel "
            f"(done={env.done}, winner={env.winner})"
        )
    view = build_view(env, 0, reveal_all=True)
    log = _replay_log(env, prev_len)
    final_cues, _ = build_cues(env, 0, since=prev_trace, reveal_all=True)
    stats.feed_cues(final_cues)
    stats.note_view(view)
    frames.append(
        {
            "t": "state",
            "view": view,
            "prompt": None,
            "log": log,
            "cues": final_cues,
            "stats": stats.stats_message(),
            "thinking": None,
            "result": {"winner": names[winner], "reason": reason},
            "caption": attach({"actor": names[winner], "text": "Wins the duel"},
                              english("Wins the duel", "view.caption.win", {})),
            "names": [n0, n1],
        }
    )
    return frames
