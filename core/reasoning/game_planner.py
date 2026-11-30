"""Turn a described game into a spec the solver can enumerate.

The language model's part is translation: reading someone's rules and saying
what the position is, what a move does, and who loses when nobody can move.
It does not work out who wins. The runtime does that by enumeration, so the
answer is checkable and the strategy it reports is the one that actually wins.

A plan that does not describe a solvable game produces nothing, and the turn
goes on as it would have.
"""

from __future__ import annotations

import json
import re
from typing import Any

from core.reasoning.finite_game import GameSpec, Move, Variable

__all__ = ["game_schema", "spec_from_plan", "plan_from_json", "describes_a_game"]

#: Words that make a message about a game with a winner, rather than about
#: anything else that has turns and players.
_ASKS_WHO_WINS = re.compile(
    r"\b(?:who\s+wins|who\s+would\s+win|winning\s+(?:move|strategy)|"
    r"best\s+(?:move|strategy|opening)|is\s+it\s+a\s+win|forced\s+win|"
    r"perfect\s+play|optimal\s+play|first\s+player|second\s+player)\b",
    re.IGNORECASE,
)
_HAS_RULES = re.compile(
    r"\b(?:your\s+turn|takes?\s+turns?|alternate|each\s+turn|per\s+turn|"
    r"you\s+lose|you\s+win|loses?\b|wins?\b|move[sd]?\b|players?\b)\b",
    re.IGNORECASE,
)


def describes_a_game(message: object) -> bool:
    """A loose gate. The solver refuses anything it cannot enumerate anyway."""
    text = str(message or "")
    return bool(_ASKS_WHO_WINS.search(text) and _HAS_RULES.search(text))


def game_schema() -> dict[str, Any]:
    """The shape of a game, as a JSON schema for a typed call."""
    return {
        "type": "object",
        "required": ["title", "variables", "moves"],
        "properties": {
            "title": {"type": "string"},
            "variables": {
                "type": "array",
                "description": (
                    "The numbers that describe a position. Prefer the quantity that "
                    "shrinks — the gap between two pieces, the size of a pile."
                ),
                "items": {
                    "type": "object",
                    "required": ["name", "initial", "low", "high"],
                    "properties": {
                        "name": {"type": "string"},
                        "initial": {"type": "integer"},
                        "low": {"type": "integer"},
                        "high": {"type": "integer"},
                    },
                },
            },
            "moves": {
                "type": "array",
                "description": "What a player may do, as a change to the variables.",
                "items": {
                    "type": "object",
                    "required": ["name", "deltas"],
                    "properties": {
                        "name": {"type": "string"},
                        "deltas": {
                            "type": "object",
                            "description": "Variable to change per step, e.g. {\"gap\": -1}.",
                            "additionalProperties": {"type": "integer"},
                        },
                        "min_step": {"type": "integer"},
                        "max_step": {"type": "integer"},
                    },
                },
            },
            "stuck_loses": {
                "type": "boolean",
                "description": "True when a player with no legal move loses.",
            },
        },
    }


def _identifier(value: object, fallback: str) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    return text or fallback


def _whole(value: Any) -> int:
    """A whole number as it was written. Anything else is refused: a half rounded down is another rule."""
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError("not a whole number")
    return int(value)


def spec_from_plan(plan: dict[str, Any]) -> GameSpec | None:
    """The game the plan describes, as it describes it, or None where that is not one that can be solved.

    Nothing in it is put right. Until 29 November 2026 a start outside its bounds was moved inside them, bounds the
    wrong way round were turned about, and a move that changed something unknown was left out. Each made another game,
    and its answer was told as an exact one to the game that had been asked about.
    """
    try:
        return _as_described(plan)
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


def _as_described(plan: dict[str, Any]) -> GameSpec | None:
    raw = dict(plan or {})
    variables = [
        Variable(name=_identifier(item["name"], ""), initial=_whole(item["initial"]), low=_whole(item["low"]),
                 high=_whole(item["high"]))
        for item in raw["variables"]
    ]
    if not all(item.name for item in variables) or len({item.name for item in variables}) < len(variables):
        return None
    moves: list[Move] = []
    for index, item in enumerate(raw["moves"]):
        deltas = {_identifier(key, ""): _whole(value) for key, value in dict(item["deltas"]).items()}
        if len(deltas) < len(item["deltas"]):
            return None
        low = _whole(item.get("min_step", 1))
        moves.append(Move(name=_identifier(item.get("name"), f"move {index + 1}"), deltas=deltas,
                          steps=(low, _whole(item.get("max_step", low)))))

    spec = GameSpec(
        title=str(raw.get("title") or "the game").strip()[:60],
        variables=tuple(variables),
        moves=tuple(moves),
        stuck_loses=bool(raw.get("stuck_loses", True)),
    )
    return None if spec.problems() else spec


def plan_from_json(text: str) -> GameSpec | None:
    """Read a game out of whatever came back, or None."""
    raw = str(text or "").strip()
    if not raw:
        return None
    for candidate in _objects(raw):
        try:
            loaded = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(loaded, dict) and loaded.get("variables"):
            spec = spec_from_plan(loaded)
            if spec is not None:
                return spec
    return None


def _objects(text: str) -> list[str]:
    found: list[str] = []
    for start, character in enumerate(text):
        if character != "{":
            continue
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    found.append(text[start : end + 1])
                    break
    return sorted(found, key=len, reverse=True)
