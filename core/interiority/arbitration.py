"""core/interiority/arbitration.py — several faculties fire at once.

Every reviewed prototype computes one mechanism at a time and none says
what happens when six are active, which is the normal case. Grief and
duty and irritation and curiosity are simultaneously true most of the
time, and how they combine decides behaviour more often than any one of
them does.

Four rules, and they are not the same rule with different weights.

**Constraints are a union, and hard beats everything.** A constraint is
not a large negative number, so it does not average with anything. If
one faculty holds an action out of the set, it is out however strongly
others want it. Overriding a soft constraint is recorded with the
faculty that held it, so a pattern of overrides is visible instead of
disappearing into a sum.

**Graded effects pass through the substrate.** Affect deltas, somatic
markers and attention biases are published into the cleft and read
through the receptor bank, so a faculty that has been firing hard for a
while is quieter than one that just started. That is what stops any
single state from holding the interior, and it happens in the transport
rather than in a limiter somebody has to remember to apply.

**Budgets compose multiplicatively and the ceiling takes the minimum.**
Two faculties each asking for more depth get more; one asking for
caution and one for speed resolve to the product, which is the honest
answer. The irreversibility ceiling is a minimum because the most
cautious active state should bound the turn.

**Conflicting action readiness is a measurement, not a tie to break.**
When the active tendencies disagree, the disagreement is reported as
``tendency_conflict``, which is exactly the input item 32 reads to
detect that the objective function is currently unstable. Silently
picking a winner would delete the signal that something is wrong.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from core.interiority.cleft import SynapticCleft, get_cleft
from core.interiority.effects import (
    ActionConstraint,
    AffectDelta,
    AttentionBias,
    BudgetDelta,
    ConstraintForce,
    Effects,
    EmotionImpulse,
    GoalDelta,
    LedgerWrite,
    RetentionClaim,
    SomaticMarker,
)
from core.interiority.faculty import Activation


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AffectBasis:
    """The readings carried by one contribution to this event's affect."""

    source: str
    provenance: str
    checks_read: tuple[str, ...]


@dataclass(frozen=True)
class TransmittedEmotion:
    """A named contribution after transmission through the cleft."""

    event_id: str
    impulse: EmotionImpulse
    basis: AffectBasis

    def grounded_for(self, event_id: str) -> bool:
        return bool(
            event_id and self.event_id == event_id and self.basis.checks_read
            and self.basis.provenance in {"measured", "inferred"}
            and self.impulse.strength > 0.0
        )

    def to_dict(self) -> dict[str, object]:
        return {
            **self.impulse.to_dict(),
            "event_id": self.event_id,
            "faculty": self.basis.source,
            "provenance": self.basis.provenance,
            "checks_read": list(self.basis.checks_read),
        }


@dataclass(frozen=True)
class Arbitrated:
    """One coherent interior state from many active faculties."""

    affect: AffectDelta
    somatic: tuple[SomaticMarker, ...]
    attention: tuple[AttentionBias, ...]
    budget: BudgetDelta
    hard_constraints: tuple[ActionConstraint, ...]
    soft_constraints: tuple[ActionConstraint, ...]
    goals: tuple[GoalDelta, ...]
    ledger: tuple[LedgerWrite, ...]
    retention: tuple[RetentionClaim, ...]
    #: Disagreement among active action tendencies, in [0, 1]. Item 32's input.
    tendency_conflict: float
    #: Dominant tendency and its share, for the receipt.
    dominant: tuple[str, float]
    #: Per-faculty intensity after transmission.
    transmitted: Mapping[str, float]
    #: Faculties that fired but whose state did not cross the cleft.
    failed_to_cross: tuple[str, ...]
    #: How many readinesses the conflict above was measured against. Without
    #: it a 1.0 from two active tendencies reads the same as a 1.0 from eight.
    tendency_vocabulary: int = 0
    declines: Mapping[str, str] = field(default_factory=dict)
    #: The event this state was appraised from, so a later outcome can be
    #: attributed back to the faculties that fired on it.
    event_id: str = ""
    #: Per-faculty intensity before transmission: what tried to cross.
    intended: Mapping[str, float] = field(default_factory=dict)
    affect_basis: tuple[AffectBasis, ...] = ()
    appraisal_affect: AffectDelta = field(default_factory=AffectDelta)
    emotion_impulses: tuple[TransmittedEmotion, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "affect": self.affect.to_dict(),
            "somatic": [m.to_dict() for m in self.somatic],
            "attention": [a.to_dict() for a in self.attention],
            "budget": self.budget.to_dict(),
            "hard_constraints": [c.to_dict() for c in self.hard_constraints],
            "soft_constraints": [c.to_dict() for c in self.soft_constraints],
            "goals": [g.to_dict() for g in self.goals],
            "retention": [r.to_dict() for r in self.retention],
            "tendency_conflict": self.tendency_conflict,
            "tendency_vocabulary": self.tendency_vocabulary,
            "dominant": list(self.dominant),
            "transmitted": dict(self.transmitted),
            "failed_to_cross": list(self.failed_to_cross),
            "declines": dict(self.declines),
            "event_id": self.event_id,
            "emotion_impulses": [impulse.to_dict() for impulse in self.emotion_impulses],
        }


#: Every action readiness a faculty in this process has actually produced.
#:
#: The denominator of the conflict measure, and measured rather than declared:
#: a faculty chooses its tendency per activation, so no list written here could
#: be relied on to be the vocabulary. It only grows, so a reading taken later
#: is against a denominator at least as large as an earlier one.
_TENDENCIES_SEEN: set[str] = set()


def _readinesses_her_faculties_name() -> frozenset[str]:
    """Every readiness a faculty of hers names in its source: the literal ``tendency=`` each passes, read once.

    The readinesses seen grow from what has been active, so a minute after a start they are the two active ones, and
    two equally weighted read as the most conflict there is. LIVE 20 November 2026, a minute after her restart:
    `interiority.tendency_conflict went nominal -> red_high at 1.0ratio`, and 91 such flips in her log. What her
    faculties can express is in their code from the start; a readiness picked at run time still enters as it is seen.
    """
    if _NAMED_IN_SOURCE:
        return _NAMED_IN_SOURCE[0]
    import ast
    from pathlib import Path

    named: set[str] = set()
    for path in sorted((Path(__file__).resolve().parent / "faculties").glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            logger.debug("a faculty's readinesses could not be read from %s: %s", path.name, exc)
            continue
        named.update(node.value.value for node in ast.walk(tree)
                     if isinstance(node, ast.keyword) and node.arg == "tendency"
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value)
    _NAMED_IN_SOURCE.append(frozenset(named))
    return _NAMED_IN_SOURCE[0]


_NAMED_IN_SOURCE: list[frozenset[str]] = []


def tendency_vocabulary() -> tuple[str, ...]:
    """The readinesses there are: those her faculties name in their source, and any other this process has seen."""

    return tuple(sorted(_TENDENCIES_SEEN | _readinesses_her_faculties_name()))


def _tendency_conflict(weights: Mapping[str, float], vocabulary: int) -> float:
    """Normalised entropy over the action readinesses this system can express.

    Zero when everything active wants the same thing, one when the states
    are spread evenly over every readiness there is. This is a measurement of
    the interior's coherence, and it is the quantity that makes upheaval
    detectable rather than something an author decides to declare.

    ``vocabulary`` is the denominator, and it is the whole difference between
    a measure of spread and a measure of nothing. Normalised by the number
    ACTIVE, two equally-weighted readinesses score 1.0 — the same as eight
    equally-weighted ones — because two of two is as even as evenness gets.
    So the most ordinary interior state there is pinned the channel at its
    ceiling, and `self.coherence`, which is one minus this, pinned at zero.

    LIVE, 2026-09-07: `interiority.tendency_conflict went nominal -> red_high
    at 1.0ratio` within a minute of boot, beside a vocabulary of eight
    readinesses of which two were active.
    """
    total = sum(weights.values())
    if total <= 0.0 or len(weights) < 2:
        return 0.0
    entropy = 0.0
    for weight in weights.values():
        if weight <= 0.0:
            continue
        p = weight / total
        entropy -= p * math.log(p)
    # Never below the number active: a reading cannot be against a vocabulary
    # smaller than what it just saw.
    denominator = max(2, vocabulary, len(weights))
    return max(0.0, min(1.0, entropy / math.log(denominator)))


def arbitrate(
    activations: Sequence[Activation],
    *,
    cleft: SynapticCleft | None = None,
    dt: float | None = None,
    event_id: str = "",
) -> Arbitrated:
    """Combine active faculties into one interior state."""
    medium = cleft or get_cleft()

    affect = AffectDelta()
    somatic: list[SomaticMarker] = []
    attention: list[AttentionBias] = []
    budget = BudgetDelta()
    hard: dict[str, ActionConstraint] = {}
    soft: dict[str, ActionConstraint] = {}
    goals: list[GoalDelta] = []
    ledger: list[LedgerWrite] = []
    retention: dict[str, RetentionClaim] = {}
    tendencies: Counter[str] = Counter()
    transmitted: dict[str, float] = {}
    intended: dict[str, float] = {}
    failed: list[str] = []
    declines: dict[str, str] = {}
    affect_basis: list[AffectBasis] = []
    emotion_impulses: dict[tuple[str, str], TransmittedEmotion] = {}

    for activation in activations:
        if activation.declined:
            declines[activation.faculty] = activation.declined
            continue
        if activation.intensity <= 0.0:
            continue

        # Everything graded crosses the medium. Release is probabilistic
        # and the receptor bank supplies the gain, so a faculty that has
        # been loud is quieter now without anybody clamping it.
        crossing = medium.release(activation.faculty, activation.intensity, dt)
        strength = crossing.postsynaptic
        transmitted[activation.faculty] = strength
        intended[activation.faculty] = activation.intensity
        if crossing.quanta_attempted > 0 and crossing.quanta_released == 0:
            failed.append(activation.faculty)

        effects = activation.effects
        scale = strength / activation.intensity if activation.intensity > 0 else 0.0
        graded = effects.scaled(scale)

        affect = affect + graded.affect
        if not graded.affect.empty or graded.emotion_impulses:
            basis = AffectBasis(
                activation.faculty,
                str(activation.receipt.get("provenance", "assumed")),
                tuple(activation.receipt.get("checks_read", ())),
            )
            if not graded.affect.empty:
                affect_basis.append(basis)
            for impulse in graded.emotion_impulses:
                contribution = TransmittedEmotion(event_id, impulse, basis)
                if contribution.grounded_for(event_id):
                    key = (impulse.emotion, impulse.evidence_ref)
                    previous = emotion_impulses.get(key)
                    if previous is None or previous.impulse.strength < impulse.strength:
                        emotion_impulses[key] = contribution
        somatic.extend(graded.somatic)
        attention.extend(graded.attention)
        goals.extend(graded.goals)
        # Ledger writes and retention claims are not graded: a record is
        # made or it is not, and a half-written obligation is worse than
        # either.
        ledger.extend(effects.ledger)
        for claim in effects.retention:
            retention[claim.memory_key] = claim

        budget = budget.compose(effects.budget)

        for constraint in effects.constraints:
            if constraint.force is ConstraintForce.HARD:
                hard[constraint.action_class] = constraint
            else:
                soft.setdefault(constraint.action_class, constraint)

        if activation.tendency:
            tendencies[activation.tendency] += strength

    # A hard constraint on an action class removes any soft one on it:
    # there is nothing left to negotiate.
    for action_class in list(soft):
        if action_class in hard:
            del soft[action_class]

    _TENDENCIES_SEEN.update(tendencies)
    vocabulary = len(tendency_vocabulary())
    conflict = _tendency_conflict(tendencies, vocabulary)
    dominant = tendencies.most_common(1)
    dominant_pair = (
        (dominant[0][0], dominant[0][1] / max(1e-9, sum(tendencies.values())))
        if dominant
        else ("", 0.0)
    )

    return Arbitrated(
        affect=affect,
        somatic=tuple(somatic),
        attention=tuple(attention),
        budget=budget,
        hard_constraints=tuple(hard.values()),
        soft_constraints=tuple(soft.values()),
        goals=tuple(goals),
        ledger=tuple(ledger),
        retention=tuple(retention.values()),
        tendency_conflict=conflict,
        tendency_vocabulary=vocabulary,
        dominant=dominant_pair,
        transmitted=transmitted,
        failed_to_cross=tuple(failed),
        declines=declines,
        event_id=event_id,
        intended=intended,
        affect_basis=tuple(affect_basis),
        emotion_impulses=tuple(emotion_impulses.values()),
    )


def permitted(
    candidates: Iterable[str], state: Arbitrated
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Filter an action set before anything scores it.

    Returns the survivors and, for each removal, the reason and the
    faculty that held it. Filtering rather than penalising is the whole
    difference between a value and a price: a penalty can be outbid by a
    large enough benefit, and this cannot.
    """
    blocked: dict[str, str] = {}
    kept: list[str] = []
    for candidate in candidates:
        reason = ""
        for constraint in state.hard_constraints:
            if candidate == constraint.action_class or candidate.startswith(
                constraint.action_class + ":"
            ):
                reason = f"{constraint.held_by}: {constraint.reason}"
                break
        if reason:
            blocked[candidate] = reason
        else:
            kept.append(candidate)
    return tuple(kept), blocked


__all__ = ["Arbitrated", "arbitrate", "permitted"]
