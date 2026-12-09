"""Both core extensions live in one process (shared-engine plan step 2, part A).

`decklight._ygoenv` links the C++ core (`build/core/libocgcore.so`), `decklight._ygoenv_rs` links tsoj's
Rust core (`build/rust/libocgcore_rs.so`). The bindings are module-local, so the two modules import
together and `CppEnv(..., core=...)` runs on either one. A short, fixed, deterministic game must play
identically on both while the cores agree, and each env must report the core it was asked for.
< 60 s on the laptop (`taskset -c 0-1`).

    PYTHONPATH=src .venv/bin/python -m pytest tests/unit/test_two_cores.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from decklight.decks import load_ydk
from decklight.engine import cpp_env
from decklight.engine.duel import DuelConfig

ROOT = Path(__file__).resolve().parents[2]
DECK0 = ROOT / "decks/gauntlet/BestowedDragon.ydk"
DECK1 = ROOT / "decks/gauntlet/BestowedDragon2.ydk"
SEED = 4242
MAX_STEPS = 5000
MIN_AGREE = 20  # decisions both cores must share before they may legitimately diverge (rules ports)


def _modules():
    """(cpp module, rust module), skipping when a build is missing (the message names its script)."""
    try:
        return cpp_env.module("cpp"), cpp_env.module("rust")
    except ImportError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def cfg():
    return DuelConfig(load_ydk(DECK0), load_ydk(DECK1), seed=SEED)


def test_both_modules_import_in_one_process():
    cpp, rs = _modules()
    assert cpp is not rs
    assert cpp.__name__.endswith("_ygoenv") and rs.__name__.endswith("_ygoenv_rs")
    # module-local binds: each module has its own Python types (before, the second registration of the
    # same C++ type was refused with "generic_type: type Engine is already registered").
    assert cpp.Engine is not rs.Engine and cpp.Env is not rs.Env
    assert cpp.OBS_VERSION == rs.OBS_VERSION == 1


def test_each_module_resolves_its_own_core(engine, cfg):
    """Both core libraries are mapped in this process and each env's duel actually runs."""
    if not Path("/proc/self/maps").exists():
        pytest.skip("no /proc/self/maps on this platform")
    for core in ("cpp", "rust"):
        env = cpp_env.CppEnv(engine, cfg, True, core=core)
        assert env.core == core
        assert env._m is cpp_env.module(core)
        obs = env.reset()
        assert obs is not None and bool(np.any(obs["action_mask"]))
        legal = np.flatnonzero(obs["action_mask"])
        obs = env.step(int(legal[0]))
        assert env.choices and not env.errors, env.errors
        del obs
    # Each extension NEEDs its own core (distinct NEEDED/RUNPATH, same OCG_* symbol names): the dynamic
    # linker must have mapped both libraries, one per module, not shared one.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if parts and parts[-1].startswith("/"):
            mapped.add(Path(parts[-1]).name)
    assert {"libocgcore.so", "libocgcore_rs.so"} <= mapped, sorted(m for m in mapped if "ocgcore" in m)


def _play(engine, cfg, core):
    """First-legal-option game to its end; returns (env, obs snapshot per decision)."""
    env = cpp_env.CppEnv(engine, cfg, True, core=core)
    obs = env.reset()
    steps = []
    for _ in range(MAX_STEPS):
        if obs is None:
            break
        legal = np.flatnonzero(obs["action_mask"])
        assert len(legal) > 0
        steps.append({k: np.array(v, copy=True) for k, v in obs.items()})
        obs = env.step(int(legal[0]))
    else:
        raise AssertionError(f"game on {core} did not finish in {MAX_STEPS} decisions")
    return env, steps


def test_same_scripted_game_on_both_cores(engine, cfg):
    """One process, one engine: the same decisions on the C++ core and on the Rust core, both to the end."""
    runs = {}
    for core in ("cpp", "rust"):
        env, steps = _play(engine, cfg, core)
        assert env.core == core
        assert env.done and env.winner in (0, 1, 2), (core, env.done, env.winner)
        assert not env.errors, (core, env.errors)
        runs[core] = (env, steps)

    (env_cpp, a), (env_rs, b) = runs["cpp"], runs["rust"]
    n = min(len(a), len(b))
    assert n >= MIN_AGREE, f"only {n} decisions compared (cpp {len(a)}, rust {len(b)})"
    first_diff = None
    for i in range(n):
        for key, va in a[i].items():
            if not np.array_equal(va, b[i][key]):
                first_diff = i
                break
        if first_diff is not None:
            break
    # The cores are ports of the same rules: this fixed game must agree from the start. From here on a
    # difference is allowed (the brief: "same decisions where the cores agree"), but never in the prefix.
    assert first_diff is None or first_diff >= MIN_AGREE, (
        f"cores diverged at decision {first_diff} (cpp {len(a)} steps, rust {len(b)} steps)"
    )
    # Same decisions on the prefix (obs arrays above), so the same choices too.
    assert list(env_cpp.choices[:n]) == list(env_rs.choices[:n])


def test_search_clone_is_decided_per_env(engine, cfg, monkeypatch):
    """The search's clone path follows each env's own core, not the process default (step 2 C).

    With the process default core = C++ (the reality duel) a branch with no root env replays its
    prefix: the C++ env cannot clone. An adopted belief world's root env runs on the Rust core and
    must clone, even though the global default (what `search_match --reality-core cpp` used to set)
    says no. `WindowSearch._branch_envs` decides per env (`cpp_env.search_clone(env.core)`).
    """
    import decklight.search.window as window_mod

    monkeypatch.setattr(cpp_env, "_DEFAULT_CORE", "cpp")
    monkeypatch.setattr(cpp_env, "SEARCH_CLONE", False)  # the global --reality-core cpp used to set
    monkeypatch.delenv("YGO_SEARCH_CLONE", raising=False)
    assert cpp_env.default_core() == "cpp"
    assert cpp_env.search_clone() is False and cpp_env.search_clone("cpp") is False
    assert cpp_env.search_clone("rust") is True

    # a world's root env on the Rust core, two decisions into the game
    root = cpp_env.CppEnv(engine, cfg, True, core="rust")
    obs = root.reset()
    prefix = []
    for _ in range(2):
        c = int(np.flatnonzero(obs["action_mask"])[0])
        prefix.append(c)
        obs = root.step(c)
    cands = [int(i) for i in np.flatnonzero(obs["action_mask"])]
    assert len(cands) >= 2, "the fixture decision has fewer than two options"
    branches = [(prefix + [c], j, c, 0) for j, c in enumerate(cands)]
    ws = window_mod.WindowSearch(engine, lambda rows: None, k=len(cands), horizon=1, samples=1, seed=0)

    calls = {"clone": 0}
    real = window_mod.WindowSearch._branch_clones

    def spy(self, *a, **kw):
        calls["clone"] += 1
        return real(self, *a, **kw)

    monkeypatch.setattr(window_mod.WindowSearch, "_branch_clones", spy)
    envs, env_obs = ws._branch_envs(cfg, True, branches, [(cfg, prefix, root)])
    assert calls["clone"] == 1, "a world on the Rust core did not take the clone path"
    assert len(envs) == len(branches) and all(e.core == "rust" for e in envs)
    assert all(o is not None for o in env_obs)
    # the same branches from a plain world (no root env): an env on the default C++ core replays
    envs2, _ = ws._branch_envs(cfg, True, branches, [cfg])
    assert calls["clone"] == 1, "a branch on the default C++ core must not clone"
    assert all(e.core == "cpp" for e in envs2)


def test_player_on_a_finished_duel_raises(engine, cfg):
    """`Env.player` reads the pending decision: with none it raised a segfault, now a Python error."""
    env = cpp_env.CppEnv(engine, cfg, True, core="cpp")
    obs = env.reset()
    for _ in range(MAX_STEPS):
        if obs is None:
            break
        obs = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
    assert obs is None and env.done, "the fixture game did not finish"
    with pytest.raises(RuntimeError, match="no pending decision"):
        _ = env.player


def test_core_is_what_it_was_asked_and_default_is_ygo_core(engine, cfg):
    default = cpp_env.default_core()
    assert default in ("cpp", "rust")
    env = cpp_env.CppEnv(engine, cfg, True)
    assert env.core == default and env._m is cpp_env.module(default)
    assert env._m is cpp_env._ygoenv  # the module attribute other code imports stays the YGO_CORE default
    for core in ("cpp", "rust"):
        e = cpp_env.CppEnv(engine, cfg, True, core=core)
        assert e.core == core and e._m is cpp_env.module(core)
    with pytest.raises(ValueError):
        cpp_env.CppEnv(engine, cfg, True, core="nope")
    # clone keeps the core (M11)
    e = cpp_env.CppEnv(engine, cfg, True, core="rust")
    e.reset()
    c = e.clone()
    assert c.core == "rust" and c._m is e._m
