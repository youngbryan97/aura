"""The matrix of a turn, a reflection, a projection or a stretch about the origin, worked out exactly."""
from __future__ import annotations

from typing import Any

__all__ = ["onto", "over", "stretch", "turn"]


def turn(angle: Any) -> Any:
    """Turning the plane about the origin, counter-clockwise, by an angle in radians."""
    import sympy as sp

    return sp.Matrix([[sp.cos(angle), -sp.sin(angle)], [sp.sin(angle), sp.cos(angle)]])


def onto(direction: Any) -> Any | None:
    """Projecting onto the line through the origin that a column points along."""
    import sympy as sp

    length = sum(one ** 2 for one in direction)
    return None if direction.shape[1] != 1 or length == 0 else sp.simplify(direction * direction.T / length)


def over(direction: Any) -> Any | None:
    """Reflecting over that line."""
    import sympy as sp

    made = onto(direction)
    return None if made is None else sp.simplify(2 * made - sp.eye(direction.shape[0]))


def stretch(by: Any, size: int = 2) -> Any:
    import sympy as sp

    return by * sp.eye(size)
