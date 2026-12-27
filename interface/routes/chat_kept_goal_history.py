"""Reopen the exact rule set behind a completed multi-result calculation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import Any

from core.runtime.executors import run_blocking_io
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_observed_procedure import _open
from interface.routes.chat_rule_recall import (
    _input_changes,
    _kept_rules,
    _plan_id,
    _previous_plan,
    _recent_checked_question,
    _retain_plan,
    _revised_source,
)


@dataclass(frozen=True, slots=True)
class CheckedGoalRequest:
    condition: str
    targets: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...] = ()

    def notation(self, rules: tuple[str, ...]) -> str:
        return dumps({"results": self.targets, "condition": self.condition, "pairs": self.pairs, "rules": rules},
                     sort_keys=True)


@dataclass(frozen=True, slots=True)
class ReopenedGoal:
    request: CheckedGoalRequest
    rules: tuple[str, ...]
    artifacts: tuple[dict[str, Any], ...]


async def reopen_checked_goal(
    said: str, recent: list[dict[str, Any]], owner: str, session: str, turn: str,
    read: Callable[[str], CheckedGoalRequest | None],
) -> ReopenedGoal | OperationOutput | None:
    if not _input_changes(said) or (prior := _recent_checked_question(recent, session, turn, read)) is None:
        return None
    asked, chain = prior
    try:
        rules = await run_blocking_io(
            _previous_plan, owner, asked.targets, chain[0], asked.notation, timeout_s=0.75,
        )
        if not rules:
            return None
        condition = _revised_source(
            asked.condition, chain, said, lambda current: replace(asked, condition=current).notation(rules),
            aliases=dict(asked.pairs) if asked.pairs else None,
        )
        if condition is None:
            return None
        records = await run_blocking_io(_kept_rules, owner, rules, timeout_s=0.75)
    except (OSError, SqliteError, TimeoutError):
        return _open("The earlier calculation is temporarily unavailable.", deferred=True)
    if not records:
        return _open("A rule used in the earlier calculation is unavailable.")
    return ReopenedGoal(replace(asked, condition=condition), rules, records)


async def retain_checked_goal(
    result: OperationOutput, owner: str, asked: CheckedGoalRequest, proof: dict[str, Any],
    *, reopened: tuple[str, ...] = (),
) -> OperationOutput:
    if not result.complete:
        return result
    from core.learning.kept_procedure_goal import kept_goal_rule_receipts

    used = kept_goal_rule_receipts(proof)
    if reopened and set(reopened) != set(used):
        return _open("The earlier rules could not be applied to the revised inputs.")
    rules = reopened or used
    reference = _plan_id(owner, asked.targets, rules) if reopened else await _retain_plan(owner, asked.targets, rules)
    stamp = sha256(asked.notation(rules).encode()).hexdigest()
    return replace(result, computation_evidence=(
        *result.computation_evidence[:2], "sha256:" + stamp, *((reference,) if reference else ()),
    ))
