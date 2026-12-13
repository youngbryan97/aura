"""Budgeted minimax over declared deterministic state transitions.

Searches deeper only after completing the current horizon. Equal states
can reuse values or one-sided bounds at the same remaining horizon.
A state must include everything that changes its legal actions or value.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action")
Value = int | float


@dataclass(frozen=True, slots=True)
class SearchDecision(Generic[Action]):
    action: Action | None
    value: Value | None
    depth: int
    visited: int
    reused: int


class _Bound(Enum):
    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"


@dataclass(frozen=True, slots=True)
class _Entry(Generic[Action]):
    value: Value
    bound: _Bound
    action: Action | None
    action_state: Hashable | None = None


class _BudgetEnded(Exception):
    pass


def search_choices(
    initial: State,
    *,
    legal: Callable[[State], Iterable[Action]],
    follow: Callable[[State, Action], State],
    maximizing: Callable[[State], bool],
    evaluate: Callable[[State, int], Value | None],
    maximum_depth: int,
    root_actions: Sequence[Action] | None = None,
    initial_depth: int = 1,
    node_limit: int | None = None,
    deadline: float = math.inf,
    stop_requested: Callable[[], bool] | None = None,
    decided: Callable[[Value], bool] | None = None,
    cache_entries: int = 16_384,
    allow_pruning: bool = True,
    root_value_bound: Value | None = None,
    value_key: Callable[[State], Hashable] | None = None,
) -> SearchDecision[Action]:
    """Choose over a deterministic graph with two opposed objectives.

    `evaluate` returns a terminal value at any depth and must return a
    value at depth zero. All values use a fixed perspective. The caller
    may stop on a completed value known to settle its objective. A cutoff
    retains the last completed horizon and records work on unfinished ones.
    The transition model and action order must stay stable during the search.
    Disable pruning when evaluating every terminal continuation is required.
    A custom value key may group states only if every horizon has the same
    value. Returning `None` from that function leaves this state uncached.
    Preferred moves remain in their original state frame.
    At the requested final horizon, a proved upper bound for a maximizing
    root (or lower bound for a minimizing root) allows a cutoff on attainment.
    """
    if not 1 <= initial_depth <= maximum_depth:
        raise ValueError("search depths must be positive and ordered")
    if cache_entries < 0 or (node_limit is not None and node_limit < 0):
        raise ValueError("search budgets must be nonnegative")

    visited = reused = 0
    table: dict[tuple[Hashable, int], _Entry[Action]] = {}

    def check_budget() -> None:
        if ((deadline != math.inf and time.monotonic() >= deadline)
                or (node_limit is not None and visited >= node_limit)
                or (stop_requested is not None and stop_requested())):
            raise _BudgetEnded

    def descend(state: State, depth: int, alpha: Value, beta: Value) -> Value:
        nonlocal visited, reused
        check_budget()
        visited += 1
        state_key = state if value_key is None else value_key(state)
        key = (state_key, depth) if value_key is None or state_key is not None else None
        entry = table.get(key) if key is not None else None
        if entry is not None and (
            entry.bound is _Bound.EXACT
            or (entry.bound is _Bound.LOWER and entry.value >= beta)
            or (entry.bound is _Bound.UPPER and entry.value <= alpha)
        ):
            reused += 1
            return entry.value

        value = evaluate(state, depth)
        if value is not None:
            if key is not None and len(table) < cache_entries:
                table[key] = _Entry(value, _Bound.EXACT, None)
            return value
        if depth == 0:
            raise ValueError("a horizon state must have a value")

        previous = table.get((state_key, depth - 1)) if entry is None and key is not None else entry
        preferred = previous.action if previous is not None and previous.action_state == state else None
        actions = _first(legal(state), preferred)
        action, value = compare(state, actions, depth, alpha, beta)
        if action is None:
            raise ValueError("a state without legal actions must have a terminal value")
        if key is not None and (key in table or len(table) < cache_entries):
            bound = _Bound.UPPER if value <= alpha else _Bound.LOWER if value >= beta else _Bound.EXACT
            table[key] = _Entry(value, bound, action, state)
        return value

    def compare(
        state: State, actions: Iterable[Action], depth: int, alpha: Value, beta: Value,
    ) -> tuple[Action | None, Value]:
        maximize = maximizing(state)
        best_value = -math.inf if maximize else math.inf
        best_action = None
        for action in actions:
            check_budget()
            value = descend(follow(state, action), depth - 1, alpha, beta)
            if best_action is None or (value > best_value if maximize else value < best_value):
                best_action, best_value = action, value
            if allow_pruning:
                if maximize:
                    alpha = max(alpha, best_value)
                else:
                    beta = min(beta, best_value)
                if alpha >= beta:
                    break
        return best_action, best_value

    completed_action = completed_value = None
    completed_depth = 0
    for depth in range(initial_depth, maximum_depth + 1):
        try:
            check_budget()
            actions = legal(initial) if root_actions is None else root_actions
            alpha, beta = -math.inf, math.inf
            if allow_pruning and depth == maximum_depth and root_value_bound is not None:
                if maximizing(initial):
                    beta = root_value_bound
                else:
                    alpha = root_value_bound
            choice, value = compare(initial, _first(actions, completed_action), depth, alpha, beta)
        except _BudgetEnded:
            break
        if choice is None:
            break
        completed_action, completed_value, completed_depth = choice, value, depth
        if decided is not None and decided(value):
            break
    return SearchDecision(completed_action, completed_value, completed_depth, visited, reused)


def _first(actions: Iterable[Action], preferred: Action | None) -> Iterable[Action]:
    """Start with an action already verified legal at this same state."""
    if preferred is None:
        yield from actions
        return
    yield preferred
    for action in actions:
        if action != preferred:
            yield action
