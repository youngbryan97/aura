"""Feeding the world model what happened, so its surprise means something.

`UnifiedWorldModel` carries a forward-dynamics model with a running surprise,
and the runtime reads that surprise in two places: affect grounding uses it as
prediction error, and the free-energy engine takes it as a signal. Nothing fed
it. The only caller of `observe` in the tree was the ontogeny organ, on its own
separate model, so the number both of those readers depend on was the surprise
of a model that had never seen anything.

A predictive model that is never shown the world does not have a low prediction
error, it has no prediction error, and the two are the same number.

The observation is the cycle's own situation as a vector: what she perceived,
what her body was doing, how she felt, what she was attending to, how much she
remembered and how many goals were open. The action is what she did about it.
Both are read from the state that just finished a turn, so the model learns the
transition the organism actually made rather than a summary written for it.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from core.runtime.errors import record_degradation
from core.runtime.thermal import body_thermal_pressure
from core.state.percepts import read_percept

__all__ = ["observation_of", "action_of", "observe_cycle"]

logger = logging.getLogger("Aura.WorldModel.Cycle")


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return default if out != out else out


def _novelty(percepts: list[Any]) -> float:
    """How much of the recent stream is unlike the rest of it."""
    if not percepts:
        return 0.0
    tail = [read_percept(item).content for item in percepts[-8:]]
    return len(set(tail)) / float(len(tail))


#: How many coordinates the recalled content enters as. The observation is
#: padded to the model's width, so this costs nothing the model did not already
#: have room for.
CONTENT_WIDTH: int = 4

#: How many tokens of the recalled context enter the coordinate. Bounded so a
#: long recollection costs no more to read than a short one.
_RECALL_TOKENS: int = 64

#: The situation as the model sees it: seventeen readings plus the coordinate
#: of what she recalled. Declared here rather than counted in a test, so a
#: widening is a deliberate edit to a contract rather than a number that broke.
OBSERVATION_READINGS: int = 17
#: What she is trying to do, as a coordinate, and how hard her most depleted
#: drive is pulling. Both sit after the recalled coordinate rather than among
#: the readings: the model has learned a weight for every position before them,
#: and an insertion would move each of those onto a feature it never saw.
GOAL_WIDTH: int = CONTENT_WIDTH
PRESSURE_READINGS: int = 1
#: What arrived, as a coordinate, between the recalled and the intended ones.
PERCEIVED_WIDTH: int = CONTENT_WIDTH
OBSERVATION_WIDTH: int = (
    OBSERVATION_READINGS + CONTENT_WIDTH + PERCEIVED_WIDTH + GOAL_WIDTH + PRESSURE_READINGS
)


def observation_of(state: Any) -> np.ndarray:
    """The situation, as the model sees it. Ordered, fixed width, no strings."""
    cognition = getattr(state, "cognition", None)
    world = getattr(state, "world", None)
    affect = getattr(state, "affect", None)
    soma = getattr(state, "soma", None)
    hardware = (getattr(soma, "hardware", {}) or {}) if soma else {}
    percepts = list(getattr(world, "recent_percepts", []) or []) if world else []
    newest = read_percept(percepts[-1]) if percepts else None
    scores = list(getattr(cognition, "memory_scores", []) or []) if cognition else []
    return np.array(
        [
            _num(len(percepts)),
            # What arrived, not only how much. A model that sees the count of
            # percepts and not their strength is being shown that something
            # happened and not what.
            _num(newest.salience) if newest is not None else 0.0,
            _num(_novelty(percepts)),
            # And how strongly what is in mind was recalled. A recollection
            # that answered the question is a different situation from one that
            # scraped in, and the ranking that says which is already computed.
            max((_num(score) for score in scores), default=0.0),
            _num(hardware.get("cpu_usage")) / 100.0,
            body_thermal_pressure(hardware) or 0.0,
            _num(getattr(affect, "valence", 0.0)) if affect else 0.0,
            _num(getattr(affect, "arousal", 0.5), 0.5) if affect else 0.5,
            _num(getattr(affect, "curiosity", 0.5), 0.5) if affect else 0.5,
            _num(getattr(cognition, "coherence_score", 1.0), 1.0) if cognition else 1.0,
            _num(getattr(cognition, "fragmentation_score", 0.0)) if cognition else 0.0,
            _num(getattr(cognition, "conversation_energy", 0.5), 0.5) if cognition else 0.5,
            _num(len(getattr(cognition, "working_memory", []) or [])) if cognition else 0.0,
            _num(len(getattr(cognition, "active_goals", []) or [])) if cognition else 0.0,
            _num(len(getattr(world, "facts", {}) or {})) if world else 0.0,
            _num(getattr(state, "phi", 0.0)),
            _num(getattr(state, "vitality", 1.0), 1.0),
            # And what she actually remembered, as a coordinate. Everything
            # above about memory is metadata: how strongly the best recollection
            # scored, and how many things are in working memory. A world model
            # shown the strength of a recall and not its content cannot let
            # remembered context contribute to what it infers — which is the
            # thing recalled context is supposed to do. Measured before this,
            # memory reached the world model at 0.22 against a bar of 0.30, and
            # it was the only channel keeping active memory from a second route
            # out of the workspace.
            *_recalled(cognition),
            # And what arrived, as a coordinate, for the same reason. The three
            # numbers above say that something came in, how strongly, and how
            # new — and not what it was. Perception reached the world model at
            # 0.17 against a bar of 0.30 on the seed-7 run of 25 September,
            # which was one of the two channels leaving the world model with an
            # in-degree of two while every other domain had eight or nine. It
            # went in here on that day, which moved the intended coordinate and
            # the pressure onto weights learned for other readings; her model
            # has learned this order since, so it stays.
            *_perceived(percepts),
            # What she is trying to do, and not only how many things. The goal
            # count above moves by one when an intention is added, among twenty
            # other inputs, and a displaced drive reached the world model at a
            # median of zero in run_023: the model was shown that she had
            # intentions and never what they were.
            *_intended(cognition),
            _pressure(state),
        ],
        dtype=np.float64,
    )


def _coordinate(text: str, width: int = CONTENT_WIDTH) -> list[float]:
    """A body of text as a coordinate: sharing most words means being close.

    Every token is projected onto every coordinate by a fixed function of the
    token, and the profile is the mean over tokens. Two contents sharing most
    of their tokens have nearly the same profile; two sharing none are
    near-orthogonal. A single hash of the whole string would not do: it has no
    magnitude, so two recollections differing by one word would sit as far
    apart as two with nothing in common, and everything downstream of this is a
    distance.

    Written here rather than imported. The subject-core schema computes the
    same shape for its own columns, and a production module reaching into the
    measurement package for it would put the instrument inside the thing being
    measured.
    """
    raw = str(text or "")
    if not raw:
        return [0.0] * width
    tokens = (raw.split() or [raw])[:_RECALL_TOKENS]
    totals = [0.0] * width
    for token in tokens:
        digest = hashlib.blake2b(
            token.encode("utf-8", "ignore"), digest_size=2 * width
        ).digest()
        for index in range(width):
            word = int.from_bytes(digest[2 * index : 2 * index + 2], "big")
            totals[index] += word / 32767.5 - 1.0
    return [value / float(len(tokens)) for value in totals]


def _perceived(percepts: Sequence[Any]) -> list[float]:
    """What just arrived, as a coordinate rather than as a strength.

    The newest few, because a turn's perception is what came in during it. The
    same argument `_recalled` makes about recollection: a model shown how loud
    an arrival was and not what it was cannot let what she perceived contribute
    to what it infers, which is the thing perception is for.
    """
    if not percepts:
        return [0.0] * CONTENT_WIDTH
    text = " ".join(read_percept(item).content for item in list(percepts)[-4:])
    return _coordinate(text)


def _recalled(cognition: Any) -> list[float]:
    """What is in mind, as a coordinate rather than as a count.

    The retrieved set first, because that is what recall put there; working
    memory when nothing was retrieved, because a turn with no recall still has
    a context.
    """
    if cognition is None:
        return [0.0] * CONTENT_WIDTH
    recalled = list(getattr(cognition, "long_term_memory", []) or [])
    text = " ".join(str(item) for item in recalled[-4:])
    if not text:
        working = list(getattr(cognition, "working_memory", []) or [])
        text = " ".join(
            str(item.get("content", "") if isinstance(item, dict) else item)
            for item in working[-4:]
        )
    return _coordinate(text)


def _intended(cognition: Any) -> list[float]:
    """What she is trying to do, as a coordinate rather than as a count.

    The newest three goals, by the text the goal engine writes for them, under
    the same projection as a recollection, so an intention and a memory that
    share their words sit near each other.
    """
    if cognition is None:
        return [0.0] * GOAL_WIDTH
    parts: list[str] = []
    for goal in list(getattr(cognition, "active_goals", []) or [])[-3:]:
        if isinstance(goal, dict):
            text = goal.get("goal") or goal.get("objective") or goal.get("description") or ""
        else:
            text = getattr(goal, "description", "") or getattr(goal, "title", "") or goal
        if text:
            parts.append(str(text))
    return _coordinate(" ".join(parts), GOAL_WIDTH)


def _pressure(state: Any) -> float:
    """How far her most depleted drive is from full, as a share of its capacity.

    Deliberation acts on the most pressing need, so of everything about
    motivation this is the number that decides what she does next. Zero when
    every drive is full or there are none to read.
    """
    motivation = getattr(state, "motivation", None)
    budgets = (getattr(motivation, "budgets", None) or {}) if motivation is not None else {}
    deepest = 0.0
    for entry in budgets.values():
        if not isinstance(entry, dict):
            continue
        capacity = _num(entry.get("capacity", 100.0), 100.0) or 100.0
        level = _num(entry.get("current", entry.get("level", capacity)), capacity)
        deepest = max(deepest, max(0.0, capacity - level) / capacity)
    return min(1.0, deepest)


def action_of(state: Any) -> np.ndarray:
    """What she did about it, as the model sees it.

    Zeros mean she did nothing this cycle, which is a real action and is
    exactly what a passive observation should look like to a forward model.
    """
    cognition = getattr(state, "cognition", None)
    world = getattr(state, "world", None)
    last = (getattr(world, "facts", {}) or {}).get("last_action", {}) if world else {}
    goals = getattr(cognition, "active_goals", []) or [] if cognition else []
    return np.array(
        [
            1.0 if last else 0.0,
            1.0 if isinstance(last, dict) and last.get("verified") else 0.0,
            1.0 if isinstance(last, dict) and last.get("actor") == "self" else 0.0,
            _num(len(goals)),
        ],
        dtype=np.float64,
    )


#: Where the memory context sits in the conditioning vector: after the four
#: action readings, in slots the model's sixteen-wide action input already had.
ACTION_READINGS: int = 4
MEMORY_CONTEXT_WIDTH: int = CONTENT_WIDTH + 2


def memory_context_of(state: Any) -> np.ndarray:
    """What she brought back from memory this cycle, as the model's transition sees it.

    The recalled content as a coordinate, how strongly the best recollection
    scored, and how intensely a memory was relived. It enters beside the action,
    in the input that advances the model's hidden state, so it conditions what
    the model predicts next: W(t+1) = f(W(t), P(t), M(t), A(t)). Inside the
    observation it was only something to reconstruct, and a gain from
    reconstructing memory is not memory informing a prediction of the world.
    """
    cognition = getattr(state, "cognition", None)
    scores = list(getattr(cognition, "memory_scores", []) or []) if cognition else []
    relived = getattr(cognition, "relived", None) if cognition else None
    intensity = _num(relived.get("intensity")) if isinstance(relived, dict) else 0.0
    return np.array(
        [*_recalled(cognition), max((_num(v) for v in scores), default=0.0), intensity],
        dtype=np.float64,
    )


def conditioning_of(state: Any) -> np.ndarray:
    """What the model's transition is conditioned on: what she did, and what she recalled."""
    return np.concatenate([action_of(state), memory_context_of(state)])


def _set_precision(state: Any, learned: Any) -> None:
    """How much this cycle's error counts: what arrived meeting what she recalled.

    Set before the model sees the cycle, on the error it reports and on the
    step it next learns by. See core/world_model/associative_novelty.py.
    """
    if learned is None:
        return
    from core.world_model.associative_novelty import Comparator

    comparator = getattr(learned, "comparator", None)
    if not isinstance(comparator, Comparator):
        comparator = Comparator()
        learned.comparator = comparator
    weight = comparator.precision(state)
    learned.prediction_precision = weight
    learned.learning_precision = weight


def observe_cycle(state: Any, world_model: Any = None) -> float | None:
    """Show the model this turn. Returns the surprise, or None if it could not.

    Total: a world model that will not take an observation is a degradation,
    never an exception into a cognitive phase.
    """
    try:
        if world_model is None:
            from core.container import ServiceContainer

            world_model = ServiceContainer.get("unified_world_model", default=None)
        if world_model is None:
            return None
        _set_precision(state, getattr(world_model, "learned", None))
        prediction = world_model.observe(observation_of(state), conditioning_of(state), learn=True)
        surprise = prediction.get("surprise") if isinstance(prediction, Mapping) else getattr(prediction, "surprise", None)
        if surprise is None:
            return None
        measured = float(surprise)
        return measured if math.isfinite(measured) else None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError) as exc:
        record_degradation(
            "world_model_cycle",
            exc,
            severity="warning",
            action="the world model did not see this cycle",
        )
        return None
