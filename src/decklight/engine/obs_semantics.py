"""Named observation-semantics versions at the training artifact boundary (ADR 0013 §4.3.1).

The v1 observation and the planned player-visible training v2 observation share every key, shape and
dtype, so an artifact alone cannot tell them apart. This module is the one spelling of the two names
and their numeric ``global[23]`` tags. It is deliberately dependency-free (no numpy, torch, model or
engine import): shards, checkpoints, the evaluator and Forge all import it.

- ``v1`` is the current product/training input: ``global[23] == OBS_VERSION_V1 == 1``.
- ``player_view.v2`` is the named player-visible training semantics: ``global[23] == 2``. It is
  *not* a model feature or a new tensor: it only names what the arrays mean. Runtime support (a v2
  observation builder / env) is deferred; this module never produces observations.

Legacy artifacts carry no metadata and are v1 by definition; a v2 artifact must carry the name, and
every consumer here fails closed on a missing, mixed, unknown or contradictory value.
"""

from __future__ import annotations

import operator

V1 = "v1"
PLAYER_VIEW_V2 = "player_view.v2"

OBS_VERSION_V1 = 1
OBS_VERSION_V2 = 2

SEMANTICS_BY_VERSION: dict[int, str] = {OBS_VERSION_V1: V1, OBS_VERSION_V2: PLAYER_VIEW_V2}
VERSION_BY_SEMANTICS: dict[str, int] = {v: k for k, v in SEMANTICS_BY_VERSION.items()}
ALL = (V1, PLAYER_VIEW_V2)


class ObsSemanticsError(ValueError):
    """An observation artifact's declared semantics are missing, unknown or contradictory."""


def canonical(value: object, where: str = "obs semantics") -> str:
    """The canonical name for a declared semantics value; rejects anything but the two known names."""
    if not isinstance(value, str):
        raise ObsSemanticsError(
            f"{where}: obs semantics must be a string, got {type(value).__name__}"
        )
    name = str(value)  # np.str_ -> plain str
    if name not in VERSION_BY_SEMANTICS:
        raise ObsSemanticsError(
            f"{where}: unknown obs semantics {name!r} (known: {', '.join(ALL)})"
        )
    return name


def version(name: str, where: str = "obs semantics") -> int:
    """The numeric ``global[23]`` tag of a named semantics."""
    return VERSION_BY_SEMANTICS[canonical(name, where)]


def integral_tag(value: object, where: str = "obs semantics") -> int:
    """A strict integer version tag: no ``int()`` coercion of ``bool``, floats (even ``1.0``) or strings."""
    if isinstance(value, bool):
        raise ObsSemanticsError(f"{where}: obs version must be an integer, got bool {value!r}")
    try:
        return operator.index(value)
    except TypeError as e:
        raise ObsSemanticsError(f"{where}: obs version must be an integer, got {value!r}") from e


def semantics_of_version(value: int, where: str = "obs semantics") -> str:
    """The named semantics of a numeric ``global[23]`` tag.

    The tag must be an actual integer (``bool``, floats — even integral ones like ``1.0`` — numeric strings
    and other coercible non-integers are malformed and refused): ``int()`` would silently map ``1.5`` to the
    v1 tag."""
    v = integral_tag(value, where)
    try:
        return SEMANTICS_BY_VERSION[v]
    except KeyError:
        raise ObsSemanticsError(
            f"{where}: unknown obs version {v} (known: "
            + ", ".join(f"{k}={v!r}" for k, v in sorted(SEMANTICS_BY_VERSION.items()))
            + ")"
        ) from None


def require_semantics(actual: str, expected: str, where: str = "obs semantics") -> str:
    """Return the canonical actual name, or raise when it differs from the expected one."""
    got = canonical(actual, f"{where} (actual)")
    want = canonical(expected, f"{where} (expected)")
    if got != want:
        raise ObsSemanticsError(f"{where}: obs semantics {got!r} != expected {want!r}")
    return got
