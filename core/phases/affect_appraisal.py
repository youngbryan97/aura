"""The affect phase's appraisal of a turn: her checks read, and felt.

The checks and the feelings they make are in core/affect/appraisal.py. This
reads each check from the ledger or model of hers that measures it, and moves
each emotion by the share of its room the appraisal gives it. The gain is the
one a percept of the same strength has, so a turn's meaning and a turn's events
move her feelings on one scale.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from core.affect.appraisal import Appraisal, OutcomeReader, appraisal_check_meanings, coping_of, evaluate_appraisal
from core.phases.affect_readings import AFFECT_UPDATE_ERRORS, RecordsADegradation, _her_agency
from core.runtime.cognitive_provenance import (
    AppraisalContribution,
    AppraisalCounterfactual,
    AppraisalPath,
    current_graph,
    record_appraisal_contributions,
)
from core.state.aura_state import AffectVector, AuraState

logger = logging.getLogger(__name__)


def _novelty() -> float | None:
    """Her latest surprise among her recent ones: her world model's, or, while she watches something, how far what she
    heard since she last spoke moved her expectations (core/together/what_moves_her.py), whichever is the greater.
    None before either has read anything.

    Her turns while watching are her remarks, and a remark was felt for her world model's surprise at her own state
    alone: what she had just heard, which moved her to speak, reached none of her feelings."""
    from core.together.what_moves_her import moved_while_watching

    return _greater(_world_surprise(), moved_while_watching())


def _greater(one: float | None, other: float | None) -> float | None:
    known = [value for value in (one, other) if value is not None]
    return max(known) if known else None


def _world_surprise() -> float | None:
    """Her world model's latest surprise among its recent ones; None before it has seen anything."""
    from core.runtime.service_registry import get_runtime_service

    model = get_runtime_service("unified_world_model", default=None)
    learned = getattr(model, "learned", None)
    if learned is None or not int(learned.get_status().get("step_count", 0) or 0):
        return None
    rank = model.surprise_rank()
    return None if rank is None else float(rank)


def _what_the_turn_named(state: AuraState) -> str:
    """The objective and the last thing said to her, the text her likes are read in."""
    cognition = state.cognition
    said = ""
    for item in reversed(list(getattr(cognition, "working_memory", []) or [])):
        if isinstance(item, dict) and item.get("role") == "user":
            said = str(item.get("content") or "")
            break
    return f"{getattr(cognition, 'current_objective', '') or ''} {said}".strip()


def _liking_of_text(text: str) -> float | None:
    """Her liking of what the turn is about: while she watches, how what she heard since she last spoke landed along her
    checked feeling direction (core/together/what_moves_her.py liking_while_watching); otherwise her record's regard
    for what the turn named."""
    from core.together.what_moves_her import liking_while_watching

    watched = liking_while_watching()
    if watched is not None:
        return float(watched)
    if not text:
        return None
    from core.conation.what_she_wants import get_what_she_wants

    return float(get_what_she_wants().regard_for_text(text))


def _liking(state: AuraState) -> float | None:
    return _liking_of_text(_what_the_turn_named(state))


def _social_need(state: AuraState) -> float | None:
    """How far her social drive is below its capacity, in [0, 1]; None when she has none.

    The drive, not the affect field called social hunger: that field held its
    default of 0.5 for every turn of a 24-turn offline life on 22 October,
    which made belonging a constant push whenever somebody spoke.
    """
    budgets = getattr(getattr(state, "motivation", None), "budgets", {}) or {}
    social = budgets.get("social")
    if not isinstance(social, dict):
        return None
    capacity = float(social.get("capacity", 0.0) or 0.0)
    if capacity <= 0.0:
        return None
    level = float(social.get("level", capacity) or 0.0)
    return max(0.0, min(1.0, (capacity - level) / capacity))


class TurnAppraisal:
    """Reads a turn's appraisal and lets it move her feelings."""

    def __init__(self, record: RecordsADegradation, *, gain: float, bump: Callable[[dict, str, float], None]) -> None:
        self._record = record
        self._gain = gain
        self._bump = bump
        self._outcomes = OutcomeReader()
        #: The warmth ledger's message count when it was last read.
        self._acts_read = 0

    def read(
        self, state: AuraState, affect: AffectVector, *, company: bool, liking: Callable[[], float | None] | None = None,
    ) -> Appraisal:
        """This turn's checks, each None where its source cannot be read."""
        checks: dict[str, Any] = {
            "company": 1.0 if company else 0.0,
            "social_need": _social_need(state),
            "fear": float(affect.emotions.get("fear", 0.0) or 0.0),
            "hope": float(affect.emotions.get("hope", 0.0) or 0.0),
        }
        try:
            from core.affect.what_it_was_worth import get_worth_ledger

            checks.update(self._outcomes.read(get_worth_ledger().read()))
        except AFFECT_UPDATE_ERRORS as exc:
            logger.debug("the turn's outcome could not be appraised: %s", exc)
        try:
            from core.social.warmth import get_warmth_ledger

            warmth = get_warmth_ledger()
            # A message heard since the last appraisal: what the person did is
            # that message, warm or objecting. Otherwise the worth channel of
            # what being met returned stands for their doing.
            if warmth.heard_count != self._acts_read:
                self._acts_read = warmth.heard_count
                checks["their_doing"] = warmth.act()
        except AFFECT_UPDATE_ERRORS as exc:
            logger.debug("what the person did could not be read: %s", exc)
        ledger = _her_agency()
        if ledger is not None:
            checks["coping"] = coping_of(int(ledger.acted), int(ledger.succeeded))
        # While she watches, what she copes with is what plays: whether she is making sense of it. Something new she
        # can make sense of is interesting, and something new she cannot is confusing (Silvia 2008); a threat to
        # someone in it is not one she has to meet (core/together/what_moves_her.py making_sense_while_watching).
        try:
            from core.together.what_moves_her import making_sense_while_watching

            sense = making_sense_while_watching()
            if sense is not None:
                checks["coping"] = sense
        except AFFECT_UPDATE_ERRORS as exc:
            logger.debug("how well she is making sense of what she watches could not be read: %s", exc)
        for name, reader in (("novelty", _novelty), ("liking", liking or (lambda: _liking(state)))):
            try:
                checks[name] = reader()
            except AFFECT_UPDATE_ERRORS as exc:
                logger.debug("the %s check could not be read: %s", name, exc)
        return Appraisal(**checks)

    # A method rather than `__call__`: the subject fork carries a phase's
    # attributes but skips callable ones, so a callable appraisal left its
    # reader out of every snapshot, and two untouched forks of one anchor
    # parted at the ninth frame (22 October).
    async def feel_in_turn(self, state: AuraState, affect: AffectVector, *, company: bool) -> dict[str, float]:
        """Read the conation ledger off the event loop before applying the appraisal."""
        text = _what_the_turn_named(state)
        try:
            observed_liking = await asyncio.to_thread(_liking_of_text, text)
        except AFFECT_UPDATE_ERRORS as exc:
            logger.debug("the liking check could not be read: %s", exc)
            observed_liking = None
        return self.feel(state, affect, company=company, liking=lambda: observed_liking)

    def feel(
        self, state: AuraState, affect: AffectVector, *, company: bool, liking: Callable[[], float | None] | None = None,
    ) -> dict[str, float]:
        """Appraise the turn and move each emotion it names; returns what it felt."""
        try:
            appraisal = self.read(state, affect, company=company, liking=liking)
            evaluated, basis = evaluate_appraisal(appraisal)
            felt = {name: value for name, value in evaluated.items() if name in affect.emotions}
            before = {name: affect.emotions[name] for name in felt}
            for name, value in felt.items():
                self._bump(affect.emotions, name, value * self._gain)
            graph = current_graph()
            if graph is not None and graph.turn_id and not graph.ended_at:
                changed = {name: affect.emotions[name] - old for name, old in before.items()
                           if affect.emotions[name] != old}
                contributions = []
                without: dict[tuple[str, ...], dict[str, float]] = {}
                for name, delta in sorted(changed.items(), key=lambda item: -abs(item[1])):
                    paths = tuple(
                        AppraisalPath(pattern.strength, pattern.checks,
                                      appraisal_check_meanings(pattern.checks))
                        for pattern in basis.get(name, ())
                    )
                    checks = tuple(dict.fromkeys(check for path in paths for check in path.checks))
                    counterfactuals = []
                    alternatives = [(check,) for check in checks]
                    if len(checks) > 1:
                        alternatives.append(checks)
                    for withheld in alternatives:
                        if withheld not in without:
                            reduced = replace(appraisal, **dict.fromkeys(withheld))
                            without[withheld], _ = evaluate_appraisal(reduced)
                        original = before[name]
                        hypothetical = {name: original}
                        self._bump(hypothetical, name, without[withheld].get(name, 0.0) * self._gain)
                        counterfactuals.append(AppraisalCounterfactual(withheld, hypothetical[name] - original))
                    contributions.append(AppraisalContribution(name, delta, checks, paths, tuple(counterfactuals)))
                record_appraisal_contributions(tuple(contributions))
            strongest = sorted(felt.items(), key=lambda item: -abs(item[1]))
            affect.markers["appraisal"] = {
                "checks": appraisal.as_dict(),
                "felt": {name: round(value, 4) for name, value in strongest if value},
            }
            return felt
        except AFFECT_UPDATE_ERRORS as exc:
            self._record(
                state,
                exc,
                stage="appraisal",
                action="kept the feelings the turn's events gave her; its meaning was not appraised",
                severity="warning",
            )
            return {}
