"""One reading of a percept, for everything that consumes the percept stream.

`AuraState.world.recent_percepts` is a list of plain dicts written by nine
different places, and until this module existed every consumer invented its own
reading of them. Affect keyed on `type` and dropped anything it did not
recognise. The workspace priced its perception bid from `salience`, which no
producer in the codebase has ever written. Half the producers omit `timestamp`,
so the recency of what she just saw read as zero.

The result was a sensory stream that arrived and went nowhere: a vision frame
was appended, counted, and could not move affect, could not compete for
broadcast, and aged instantly. A percept nothing can read is not perception.

So the reading lives in one place, next to the state it reads. Producers stay
as they are — they write what is natural at the site — and every consumer gets
the same four values out: what kind of event it was, how strong, how much it
deserves attention, and when it happened.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_INTENSITY",
    "PERCEPT_EMOTIONS",
    "Percept",
    "drop_consumed",
    "emit_percept",
    "fresh_for",
    "mark_consumed",
    "reweight_stream",
    "read_percept",
    "withdraw",
]

#: Where a percept records which consumers have already taken it. A consumer
#: that deletes what it has processed is not preventing double-processing, it
#: is deleting the event for everyone downstream of it — which is what the
#: affect phase did, so the workspace, the world model, the phi estimate and
#: the state's own reading of perception all saw an empty stream on every turn
#: after affect had run.
CONSUMED_KEY: str = "consumed_by"

#: What a percept with no stated strength is worth. Half, because a producer
#: that does not say has no opinion, and the alternative — zero — silently
#: deletes the event on the way to every consumer that multiplies by it.
DEFAULT_INTENSITY: float = 0.5


#: What each kind of percept is allowed to move, and which emotions. It lived
#: inside the affect phase that reads it, so the vocabulary percepts arrive in
#: was invisible to everything else — including the content experiment, whose
#: percept grid has to be built from the mechanism rather than from whoever
#: wrote the experiment. It belongs beside the percept it describes.
PERCEPT_EMOTIONS: dict[str, list[str]] = {
    # Being addressed draws her attention and is company. Whether the person is
    # to be trusted, or what they said warms or gladdens her, depends on what
    # the message meant, which is the appraisal's (core/affect/appraisal.py):
    # with those here every message raised trust, and her named mood read
    # "trust" in 80 of 90 live readings on 22 October.
    "interaction": ["interest", "belonging"],
    "positive_interaction": ["joy", "trust", "happiness", "interest", "pride", "gratitude", "warmth", "hope", "satisfaction", "belonging"],
    "extended_dialogue": ["happiness", "interest", "curiosity", "warmth", "hope", "belonging"],
    "deep_expression": ["interest", "trust", "curiosity", "satisfaction", "inspiration"],
    "novel_stimulus": ["surprise", "anticipation", "wonder", "excitement", "curiosity"],
    "discovery": ["wonder", "excitement", "interest", "curiosity", "pride", "hope"],
    "error": ["fear", "sadness", "unhappiness", "dread", "upset", "frustration", "confused"],
    "threat_detected": ["fear", "dread", "upset", "vulnerability"],
    "goal_achieved": ["joy", "anticipation", "happiness", "excitement", "pride", "satisfaction", "hope", "relief"],
    "memory_replay": ["sadness", "joy", "trust", "nostalgia", "warmth", "belonging"],
    "monotony": ["boredom", "apathy", "loneliness", "indifference"],
    # Two of her own wants pressing against each other. Not distress: what
    # Oddisee reports of it is that the contradictions got him feeling strange,
    # which is disorientation about himself rather than fear of the world.
    "inner_conflict": ["confused", "frustration", "anticipation"],
    # What she expected is what happened. Not achievement and not relief: the
    # feeling of a prediction landing, which is why trust in her own model is
    # in it alongside the satisfaction.
    "expectation_met": ["satisfaction", "trust", "pride", "interest"],
    # A pattern she had come to trust, turned. Not the startle of a surprise
    # with nothing under it: the chill a listener gets when the ninth return of
    # a hook changes one thing, which is why it carries awe and joy.
    "frisson": ["awe", "wonder", "surprise", "joy"],
    # Up from a low that is still being held. Relief and hope, and the pride
    # of having lasted, which is what the reversal in that record is made of.
    "the_turn": ["relief", "hope", "pride", "gratitude", "satisfaction"],
    # Somebody said something warm about her. Being cared about is a thing
    # that happens to her, and she had no channel for either end of it.
    "cared_for": ["warmth", "gratitude", "trust", "belonging", "hope"],
    # Three types the tree emits that this map had no entry for, so a
    # phase crash, an apology and every stimulus injected through the
    # compatibility bridge arrived and moved nothing. An internal error
    # is an error; a self-correction is an error about her own output,
    # without the part that is afraid of the world.
    "internal_error": ["fear", "sadness", "unhappiness", "dread", "upset", "frustration", "confused"],
    # The body under strain. This type was already listed as a threat
    # a few lines up, and until the proprioceptive loop emitted one,
    # nothing in the tree ever produced it — so a machine at ninety
    # percent load reached her feeling through nothing at all.
    "resource_pressure": ["fear", "upset", "frustration", "vulnerability"],
    "self_correction": ["sadness", "unhappiness", "upset", "frustration", "confused"],
    "disconnection": ["unhappiness", "apathy", "loneliness", "longing"],
    "neural_decode": ["anticipation", "surprise"]  # Base neural burst
}

def _number(value: Any, fallback: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    if out != out:  # NaN
        return fallback
    return out


@dataclass(frozen=True, slots=True)
class Percept:
    """A percept as every consumer should see it."""

    kind: str
    content: str
    intensity: float
    salience: float
    timestamp: float
    raw: Mapping[str, Any]

    @property
    def age(self) -> float:
        return max(0.0, time.time() - self.timestamp) if self.timestamp > 0 else 0.0


def read_percept(item: Any, *, now: float | None = None) -> Percept:
    """The four numbers, however the producer chose to write them.

    `salience` falls back to `intensity` rather than to zero. A producer that
    states how strong an event was has said how much attention it deserves; the
    two are separate only when a producer sets them apart on purpose.
    """
    if not isinstance(item, Mapping):
        return Percept(
            kind="unknown",
            content=str(item)[:240],
            intensity=DEFAULT_INTENSITY,
            salience=DEFAULT_INTENSITY,
            timestamp=0.0,
            raw={},
        )
    kind = str(item.get("type") or item.get("role") or item.get("source") or "unknown")
    content = item.get("content")
    if content is None:
        payload = item.get("payload")
        content = str(payload) if payload is not None else ""
    intensity = max(0.0, min(1.0, _number(item.get("intensity"), DEFAULT_INTENSITY)))
    salience = max(0.0, min(1.0, _number(item.get("salience"), intensity)))
    stamp = _number(item.get("timestamp"), 0.0)
    if stamp <= 0.0:
        # A producer that did not stamp it is telling us it happened now; the
        # alternative reading, epoch zero, makes it infinitely old.
        stamp = float(now if now is not None else time.time())
    return Percept(
        kind=kind,
        content=str(content)[:240],
        intensity=intensity,
        salience=salience,
        timestamp=stamp,
        raw=item,
    )


def mark_consumed(item: Any, by: str) -> None:
    """Record that one consumer has taken this percept. It stays in the stream."""
    if not isinstance(item, MutableMapping):
        return
    seen = item.get(CONSUMED_KEY)
    if isinstance(seen, list):
        if by not in seen:
            seen.append(by)
    else:
        item[CONSUMED_KEY] = [by]


def fresh_for(percepts: Any, by: str) -> list[Any]:
    """The percepts this consumer has not taken yet, oldest first."""
    if not isinstance(percepts, list):
        return []
    out = []
    for item in percepts:
        seen = item.get(CONSUMED_KEY) if isinstance(item, Mapping) else None
        if not isinstance(seen, list) or by not in seen:
            out.append(item)
    return out


def drop_consumed(world: Any, by: str) -> int:
    """Forget the percepts this consumer already took on an earlier pass.

    Called by the consumer at the start of its own pass, this gives a percept a
    lifetime of exactly one turn: long enough for every later stage of the turn
    to see what arrived, short enough that the stream never grows and the count
    of it still means something.
    """
    percepts = getattr(world, "recent_percepts", None)
    if not isinstance(percepts, list):
        return 0
    keep = fresh_for(percepts, by)
    dropped = len(percepts) - len(keep)
    if dropped:
        percepts[:] = keep
    return dropped



def withdraw(world: Any, source: str) -> None:
    """Take back every percept `source` put in the stream, for when it no longer stands behind them.

    A new list, so a state this one was derived from keeps what it had.
    """
    world.recent_percepts = [
        item for item in world.recent_percepts if not (isinstance(item, Mapping) and item.get("source") == source)
    ]


def _attend(record: dict[str, Any]) -> None:
    """Raise the salience of an arriving percept that matches what won attention.

    Biased competition, and the one coupling global workspace theory is most
    explicit about: what is globally available biases the perceptual systems.
    The broadcast reached recurrent cognition, the self model, affect and
    deliberation, and perception was not among its consumers — so nothing she
    was attending to could change what she noticed next, and the only route
    into perception at all was the readback of a file she had just written.

    The gain carries no constant of its own. Attention can at most close the
    gap to full salience, in proportion to how much of the percept the
    broadcast shares and how strongly the broadcast won: a percept with nothing
    in common with what is attended is left exactly as it arrived.
    """
    try:
        from core.runtime.service_registry import get_runtime_service

        workspace = get_runtime_service("global_workspace", default=None)
        attention = getattr(workspace, "last_broadcast_attention", None)
        if not isinstance(attention, Mapping):
            return
        priority = max(0.0, min(1.0, float(attention.get("priority", 0.0) or 0.0)))
        if priority <= 0.0:
            return
        overlap = _overlap(str(record.get("content", "")), str(attention.get("content", "")))
        if overlap <= 0.0:
            return
        salience = max(0.0, min(1.0, float(record.get("salience", 0.0) or 0.0)))
        gained = salience + (1.0 - salience) * overlap * priority
        record["salience"] = max(0.0, min(1.0, gained))
        record["attended"] = round(gained - salience, 4)
    # not a failure: the comment below says it: a percept that cannot be biased is
    # still a percept.
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # A percept that cannot be biased is still a percept.
        return


def _overlap(text: str, attended: str) -> float:
    """The share of this percept's words that the broadcast also carries."""
    words = {word for word in text.lower().split() if len(word) > 2}
    if not words:
        return 0.0
    theirs = {word for word in attended.lower().split() if len(word) > 2}
    if not theirs:
        return 0.0
    return len(words & theirs) / len(words)


def word_overlap(text: str, other: str) -> float:
    """The share of `text`'s words that `other` also carries. See `_overlap`."""
    return _overlap(text, other)


def prime_stream(world: Any, recalled: Any) -> int:
    """Raise the salience of the percepts that what was just recalled bears on.

    Memory disambiguates perception. Of several things arriving at once, the
    one a recollection is about is the one taken as meant: prior exposure
    speeds and sharpens the perception of what it resembles (Tulving and
    Schacter, "Priming and human memory systems", Science 247, 1990). Recall
    reached affect, the workspace and deliberation and never reached what she
    noticed, so the stream ranked percepts by how they arrived and nothing she
    remembered could change which of them mattered.

    The gain has the same shape as attention's and no constant of its own: a
    percept closes the gap to full salience in proportion to how much of it
    the recollection carries and how strongly that recollection was recalled.
    A recollection put into the stream by recall itself is not primed by
    recall. Returns how many percepts moved.
    """
    percepts = getattr(world, "recent_percepts", None)
    if not isinstance(percepts, list):
        return 0
    pairs = []
    for entry in recalled or ():
        try:
            text, score = entry
            pairs.append((str(text), max(0.0, min(1.0, float(score)))))
        except (TypeError, ValueError):
            continue
    if not pairs:
        return 0
    moved = 0
    for item in percepts:
        if not isinstance(item, MutableMapping) or item.get("source") == "memory_retrieval":
            continue
        content = str(item.get("content", ""))
        gain = max((_overlap(content, text) * score for text, score in pairs), default=0.0)
        if gain <= 0.0:
            continue
        salience = max(0.0, min(1.0, float(item.get("salience", 0.0) or 0.0)))
        gained = salience + (1.0 - salience) * gain
        if abs(gained - salience) > 1e-9:
            item["salience"] = max(0.0, min(1.0, gained))
            item["primed"] = round(gained - salience, 4)
            moved += 1
    return moved


def reweight_stream(world: Any, attention: Any) -> int:
    """Re-weight the live stream against what is being attended to now.

    `_attend` raises the salience of a percept as it arrives, which covers
    onset and nothing after it. Attention is not an onset effect: what wins the
    competition keeps biasing the perceptual systems for as long as it holds,
    and a percept already in the stream when attention shifts should feel the
    shift too. Without this, the only way the workspace could reach perception
    was by a percept happening to arrive in the same tick as the broadcast,
    which made the whole channel fire on a coincidence — measured at an effect
    of 0.17 against a bar of 0.30, replicating in three conditions of eight.

    The gain carries no constant of its own, and it only ever closes the gap
    towards full salience in proportion to the overlap and the broadcast's
    strength. A percept with nothing in common with what is attended comes back
    exactly as it was. Returns how many percepts moved.
    """
    percepts = getattr(world, "recent_percepts", None)
    if not isinstance(percepts, list) or not isinstance(attention, Mapping):
        return 0
    priority = max(0.0, min(1.0, float(attention.get("priority", 0.0) or 0.0)))
    if priority <= 0.0:
        return 0
    content = str(attention.get("content", ""))
    moved = 0
    for item in percepts:
        if not isinstance(item, MutableMapping):
            continue
        overlap = _overlap(str(item.get("content", "")), content)
        if overlap <= 0.0:
            continue
        salience = max(0.0, min(1.0, float(item.get("salience", 0.0) or 0.0)))
        gained = salience + (1.0 - salience) * overlap * priority
        if abs(gained - salience) > 1e-9:
            item["salience"] = max(0.0, min(1.0, gained))
            moved += 1
    return moved


def emit_percept(
    world: Any,
    kind: str,
    *,
    content: str = "",
    intensity: float = DEFAULT_INTENSITY,
    salience: float | None = None,
    **extra: Any,
) -> dict[str, Any] | None:
    """Append a percept carrying everything a consumer needs. Trims the stream."""
    percepts = getattr(world, "recent_percepts", None)
    if not isinstance(percepts, list):
        return None
    record: dict[str, Any] = {
        "type": str(kind),
        "content": str(content)[:512],
        "intensity": max(0.0, min(1.0, float(intensity))),
        "salience": max(0.0, min(1.0, float(intensity if salience is None else salience))),
        "timestamp": time.time(),
    }
    record.update(extra)
    _attend(record)
    percepts.append(record)
    trim = getattr(world, "trim_percepts", None)
    if callable(trim):
        trim()
    return record
