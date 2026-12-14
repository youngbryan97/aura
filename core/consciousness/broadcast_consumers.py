"""What a broadcast reaches, other than a log line.

The workspace runs a real competition: candidates carry perceptual, affective,
memorial, intentional and metacognitive content, priority is shaped by affect
and free energy, there is a winner per tick, an ignition threshold and winner
fatigue. Then the winner was handed to an attention schema, an event emitter,
and a list of registered processors that nothing ever registered anything on.

Global availability is the whole content of the workspace idea. A broadcast
that no specialised process consumes has not been broadcast; it has been
logged. So these are the consumers, one per domain the winner is supposed to
become available to, and each one does the smallest real thing that domain
would do with it.

The recurrent cognition consumer is the one worth pointing at:
`LiquidSubstrate.encode_text_to_stimulus` was written to turn content into a
stimulus vector for the substrate and was called from nowhere. The winning
content now drives it, which is the reentrant half of global access — what wins
changes the substrate, the substrate shapes the next competition.

Every consumer is cheap, total, and returns rather than raises. The workspace
wraps them anyway; failing quietly inside one of these would still cost the
tick that called it.
"""

from __future__ import annotations

import contextvars
import logging
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core.consciousness.global_workspace import BroadcastEffect, ContentType
from core.runtime.errors import record_degradation
from core.runtime.matched_progress import CHECK_PROGRESS_SCHEMA, CHECK_PROGRESS_SOURCE

__all__ = [
    "consumer_activity",
    "register_broadcast_consumers",
    "reset_consumer_activity",
]

logger = logging.getLogger("Aura.Consciousness.Broadcast")

INQUIRY_OBSERVATION_SOURCE = "inquiry_observation"
_INQUIRY_OBSERVATION_SCHEMA = "aura.inquiry_observation.v1"
_INVOCATION_SOURCE = "invoking_herself"
_INVOCATION_SCHEMA = "aura.invoked_herself.v1"


@dataclass(frozen=True, slots=True)
class InquiryObservation:
    """Coverage of a source-bound read, with no claims about the entries' truth."""

    requested_count: int | None
    observed_count: int

    @property
    def complete(self) -> bool:
        return self.observed_count > 0 and self.requested_count in (None, self.observed_count)

    def workspace_payload(self) -> dict[str, Any]:
        return {
            "schema": _INQUIRY_OBSERVATION_SCHEMA,
            "requested_count": self.requested_count,
            "observed_count": self.observed_count,
        }


FILE_OBSERVATION_SOURCE = "file_observation"
_FILE_OBSERVATION_SCHEMA = "aura.file_observation.v1"


class FileDisposition(StrEnum):
    OBSERVED = "observed"
    PARTIAL = "partial"
    PRESENT = "present"
    ABSENT = "absent"
    EFFECT_VERIFIED = "effect_verified"

    def workspace_payload(self) -> dict[str, str]:
        return {"schema": _FILE_OBSERVATION_SCHEMA, "disposition": self.value}


def _recurrent_stimulus_content(winner: Any) -> str | None:
    """Project verified specialist dispositions and observed coverage into recurrent input."""
    metadata = getattr(winner, "metadata", None)
    payload = metadata.get("payload") if isinstance(metadata, dict) else None
    if getattr(winner, "source", None) == CHECK_PROGRESS_SOURCE:
        if not isinstance(payload, dict) or payload.get("schema") != CHECK_PROGRESS_SCHEMA:
            return None
        gained, passed, checked = (payload.get(key) for key in ("gained", "passed", "checked"))
        if any(type(count) is not int for count in (gained, passed, checked)) or not 0 < gained <= passed <= checked:
            return None
        return f"Measured progress: {gained} more checks pass. {passed} of {checked} now pass."
    if isinstance(payload, dict):
        if winner.source == FILE_OBSERVATION_SOURCE and payload.get("schema") == _FILE_OBSERVATION_SCHEMA:
            try:
                disposition = FileDisposition(payload.get("disposition"))
            except ValueError:
                pass
            else:
                return {
                    FileDisposition.OBSERVED: "The requested file read returned an observation.",
                    FileDisposition.PARTIAL: "Only part of the requested file observation fits in the reply.",
                    FileDisposition.PRESENT: "The requested path was observed to exist.",
                    FileDisposition.ABSENT: "The requested path was observed to be absent.",
                    FileDisposition.EFFECT_VERIFIED: "The requested file operation had a verified effect.",
                }[disposition]
        if winner.source == INQUIRY_OBSERVATION_SOURCE and payload.get("schema") == _INQUIRY_OBSERVATION_SCHEMA:
            requested = payload.get("requested_count")
            observed = payload.get("observed_count")
            if ("requested_count" in payload and type(observed) is int and observed > 0
                    and (requested is None or (type(requested) is int and requested >= observed))):
                if requested is None:
                    return f"Source inquiry observed {observed} entries."
                coverage = "complete" if observed == requested else "partial"
                return f"Source inquiry {coverage}. Observed {observed} of {requested} requested entries."
        if winner.source == _INVOCATION_SOURCE and payload.get("schema") == _INVOCATION_SCHEMA:
            digest = payload.get("receipt_sha256")
            if (payload.get("verified") is True
                    and isinstance(digest, str) and len(digest) == 64
                    and all(character in "0123456789abcdef" for character in digest)):
                outcome = payload.get("outcome")
                if outcome == "checked":
                    return "A specialist computation completed and its checks passed."
                if outcome in ("proved", "refuted"):
                    return f"The checked specialist result {outcome} the claim."
    if getattr(winner, "source", None) in {FILE_OBSERVATION_SOURCE, INQUIRY_OBSERVATION_SOURCE, _INVOCATION_SOURCE}:
        return None
    return str(winner.content)[:512]



def _winner(event: Any) -> Any:
    winners = getattr(event, "winners", None) or []
    return winners[0] if winners else None


#: Which need each kind of broadcast content serves. The budgets are named
#: for what they are, and so are the sources, so this is a reading of both
#: rather than an invention: an exchange is social contact, a percept or a
#: recollection or an unprecedented moment is something learned, noticing one's
#: own incoherence is integrity, the body is energy, and an intention pursued
#: is growth.
SOURCE_DRIVES: dict[str, str] = {
    "exchange": "social",
    "perception": "curiosity",
    "memory": "curiosity",
    "ontogeny": "curiosity",
    "world_model": "curiosity",
    "substrate": "energy",
    "interoception": "energy",
    "metacognition": "integrity",
    "self": "integrity",
    "deliberation": "growth",
}


#: Which need each feeling bears on. Written out rather than derived by
#: stripping a prefix: `affect_joy` is not a drive called joy, and no budget has
#: ever been called that. Prefix-stripping was defining psychology, and what it
#: defined was five budgets and thirty emotions that mostly named none of them.
#:
#: The mapping is by what the feeling is about. Warmth and its absence are
#: about company. Interest and its absence are about finding out. Fear and
#: vulnerability are about holding together. Frustration and anger are about
#: not yet being able, which is what growth is the drive for.
AFFECT_DRIVES: dict[str, str] = {
    "joy": "social",
    "trust": "social",
    "warmth": "social",
    "belonging": "social",
    "happiness": "social",
    "gratitude": "social",
    "loneliness": "social",
    "longing": "social",
    "sadness": "social",
    "curiosity": "curiosity",
    "interest": "curiosity",
    "wonder": "curiosity",
    "anticipation": "curiosity",
    "surprise": "curiosity",
    "excitement": "curiosity",
    "boredom": "curiosity",
    "apathy": "curiosity",
    "fear": "integrity",
    "dread": "integrity",
    "vulnerability": "integrity",
    "upset": "integrity",
    "terror": "integrity",
    "unhappiness": "integrity",
    "frustration": "growth",
    "anger": "growth",
    "confused": "growth",
    "disgust": "growth",
    "pride": "growth",
    "satisfaction": "growth",
    "hope": "growth",
    "relief": "growth",
    "inspiration": "growth",
    "nostalgia": "social",
    "love": "social",
    "empathy": "social",
    "admiration": "social",
    "contempt": "social",
    "submission": "social",
    "awe": "curiosity",
    "amusement": "curiosity",
    "indifference": "curiosity",
    "cynicism": "integrity",
    "remorse": "integrity",
    "aggressiveness": "growth",
}


def _drive_served(source: str) -> str:
    """The budget a broadcast from this source replenishes, or an empty name."""
    if source.startswith("drive_"):
        return source[len("drive_") :]
    if source.startswith("affect_"):
        return AFFECT_DRIVES.get(source[len("affect_") :], "")
    return SOURCE_DRIVES.get(source, "")


#: How often each consumer was called and how often it changed anything.
#:
#: A consumer that returns early every time is a registered processor with no
#: effect, and registration alone cannot tell you: the list of what is wired
#: looks the same either way. Every one of these takes the winner and writes
#: somewhere its destination domain reads, so a run where one of them never
#: writes is a run where global access is narrower than the report says.
_CALLED: dict[str, int] = {}
_WROTE: dict[str, int] = {}
#: Ran with a winner to act on and reported no write. Counted separately
#: because it is neither "wrote" nor "was never called", and the two it sits
#: between are the two this monitor exists to tell apart.
_QUIET: dict[str, int] = {}

#: Which consumer is running, so :func:`_wrote` needs no argument and the
#: consumers keep the signature the workspace calls them with.
@dataclass
class _ConsumerInvocation:
    name: str
    wrote: bool = False


_RUNNING: contextvars.ContextVar[_ConsumerInvocation | None] = contextvars.ContextVar(
    "broadcast_consumer", default=None,
)


def _wrote() -> None:
    """The running consumer changed the state its destination reads.

    Called at the point the write lands, never before it. Everything this
    monitor reports rests on that being true.
    """
    invocation = _RUNNING.get()
    if invocation is not None:
        invocation.wrote = True
        _WROTE[invocation.name] = _WROTE.get(invocation.name, 0) + 1


def _counted(name: str, consumer: Any) -> Any:
    """Wrap a consumer so the run can say whether it ever did anything.

    A consumer that ran with a winner and reported nothing used to be counted
    as having written, on the ground that calling a working consumer dead is
    worse. That reasoning had a hole big enough to swallow the whole monitor:
    nothing ever set the marker, so EVERY write in this report was the
    fallback inventing one, and a consumer that silently did nothing was
    indistinguishable from one that worked — which is the state of affairs the
    file was written to detect.

    So the invention is gone and the third state is named instead. A consumer
    that does not report is `ran_without_writing`, which is a thing a person
    can go and look at.
    """
    import functools

    @functools.wraps(consumer)
    async def counted(event: Any) -> BroadcastEffect:
        _CALLED[name] = _CALLED.get(name, 0) + 1
        invocation = _ConsumerInvocation(name)
        token = _RUNNING.set(invocation)
        try:
            await consumer(event)
        finally:
            _RUNNING.reset(token)
        if not invocation.wrote and _winner(event) is not None:
            _QUIET[name] = _QUIET.get(name, 0) + 1
        return BroadcastEffect(name, invocation.wrote)

    return counted


def consumer_activity() -> dict[str, Any]:
    """Which broadcast consumers have done anything, and which never have."""
    return {
        "called": dict(sorted(_CALLED.items())),
        "wrote": dict(sorted(_WROTE.items())),
        "ran_without_writing": dict(sorted(_QUIET.items())),
        "never_wrote": sorted(name for name in _CALLED if not _WROTE.get(name)),
    }


def reset_consumer_activity() -> None:
    _CALLED.clear()
    _WROTE.clear()
    _QUIET.clear()


def register_broadcast_consumers(workspace: Any, *, substrate: Any = None) -> list[str]:
    """Wire the winner to the domains it is supposed to become available to.

    Returns the names of the consumers that were registered, so a caller can
    record which ones this runtime actually has rather than assuming all of
    them.
    """
    if workspace is None or not hasattr(workspace, "register_processor"):
        return []

    registered: list[str] = []

    async def to_recurrent_cognition(event: Any) -> None:
        """The winner stimulates the substrate. The reentrant half of access."""
        winner = _winner(event)
        if winner is None or substrate is None:
            return
        try:
            content = _recurrent_stimulus_content(winner)
            if content is None:
                return
            stimulus = substrate.encode_text_to_stimulus(content)
            # `encode_text_to_stimulus` and `inject_stimulus` were written for
            # each other and nothing connected them. The weight is the winner's
            # own effective priority, so a broadcast that barely won barely
            # moves the substrate.
            changed = await substrate.inject_stimulus(
                stimulus, weight=min(1.0, max(0.0, float(winner.effective_priority)))
            )
            if changed is True:
                _wrote()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "broadcast_consumers",
                exc,
                severity="debug",
                action="the substrate did not take the broadcast stimulus",
            )

    async def to_self_model(event: Any) -> None:
        """What she is attending to is part of what she knows about herself."""
        winner = _winner(event)
        if winner is None:
            return
        try:
            from core.container import ServiceContainer

            model = ServiceContainer.get("self_model", default=None)
            beliefs = getattr(model, "beliefs", None)
            if beliefs is None:
                return
            beliefs["attending:source"] = str(winner.source)[:64]
            beliefs["attending:priority"] = round(float(winner.effective_priority), 4)
            _wrote()
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("broadcast_consumers", exc, severity="debug",
                               action="the self model did not record the broadcast")

    async def to_affect(event: Any) -> None:
        """Compose the arousal updates pending the next affect phase."""
        winner = _winner(event)
        if winner is None:
            return
        try:
            kind = getattr(winner, "content_type", None)
            level = float(getattr(workspace, "ignition_level", 0.0) or 0.0)
            priority = float(winner.effective_priority)
            if (not isinstance(kind, ContentType) or kind in (ContentType.UNKNOWN, ContentType.AFFECTIVE)
                    or not math.isfinite(level) or not math.isfinite(priority) or level <= 0):
                return
            level = min(1.0, level)
            priority = max(0.0, min(1.0, priority))
            pending = getattr(workspace, "last_broadcast_arousal", None)
            if pending is not None:
                # Each ignition applies x -> (1 - level) * x + level * priority.
                # Their composition has the same form and needs constant space.
                previous_weight = (1.0 - level) * pending["ignition"]
                combined = level + previous_weight
                priority = (level * priority + previous_weight * pending["priority"]) / combined
                level = combined
            workspace.last_broadcast_arousal = {
                "ignition": level,
                "priority": priority,
            }
            _wrote()
        except (AttributeError, TypeError, ValueError) as exc:
            record_degradation("broadcast_consumers", exc, severity="debug",
                               action="affect did not take the broadcast")

    async def to_deliberation(event: Any) -> None:
        """Make what the workspace attended to available to the motivation phase.

        The motivation phase already treats attention as satisfying: active
        conversation slows the social drive's decay and then replenishes it.
        Winning the broadcast is the same thing measured at the competition
        rather than at the conversation, so it is left where that phase reads
        it and applied there.

        It used to fire only for a `drive_` winner. Drive candidates enter the
        competition through an alert gated at seventy percent urgency and five
        minutes since the last one, so in an ordinary hour of thinking this
        consumer set nothing at all and attention had no motivational
        consequence whatsoever. Every source serves some need — attending to an
        exchange satisfies the social one, to a recollection or a percept the
        curious one, to her own coherence the integrity one — and the mapping
        is written down rather than left to a prefix that almost never matches.

        The first version called `note_pressure` on the goal engine, which has
        no such method — a guarded no-op, in the file written to fix exactly
        that.
        """
        winner = _winner(event)
        if winner is None or getattr(winner, "drive_reserve", None) is not None:
            # Broadcasting a measurement of a shortfall does not satisfy it.
            return
        try:
            source = str(getattr(winner, "source", ""))
            drive = _drive_served(source)
            if not drive:
                return
            workspace.last_drive_attention = {
                "drive": drive,
                "priority": max(0.0, min(1.0, float(winner.effective_priority))),
            }
            _wrote()
        except (AttributeError, TypeError, ValueError) as exc:
            record_degradation("broadcast_consumers", exc, severity="debug",
                               action="deliberation did not take the broadcast")

    async def to_perception(event: Any) -> None:
        """What is globally available biases what is noticed next.

        The one coupling the theory is most explicit about, and the one this
        file did not have: the broadcast reached recurrent cognition, the self
        model, affect and deliberation, and perception was not among them. So
        nothing she was attending to could change what she noticed, and the
        only route into perception at all was the readback of a file she had
        just written.

        Left on the workspace, where `core.state.percepts.emit_percept` reads
        it as an arriving percept is stamped — the same device the affect
        consumer uses, and for the same reason: a consumer that writes where
        its destination cannot look is a consumer that does not count.
        """
        winner = _winner(event)
        if winner is None:
            return
        try:
            workspace.last_broadcast_attention = {
                "source": str(winner.source)[:64],
                "content": str(winner.content)[:512],
                "priority": max(0.0, min(1.0, float(winner.effective_priority))),
            }
            metadata = getattr(winner, "metadata", {})
            if isinstance(metadata, dict) and "device_prediction_errors" in metadata:
                from core.container import ServiceContainer

                model = ServiceContainer.peek("unified_world_model", default=None)
                pump = ServiceContainer.peek("perceptual_pump", default=None)
                dynamics = getattr(model, "device_dynamics", None)
                if dynamics is not None and pump is not None:
                    samples = [item.get("sampled_ns") for item in metadata["device_prediction_errors"]
                               if isinstance(item, dict) and type(item.get("sampled_ns")) is int]
                    if samples and len(set(samples)) == 1:
                        sampled_ns = samples[0]
                        errors = dynamics.latest_errors(after_ns=sampled_ns - 1)
                        if errors and errors[0].sampled_ns == sampled_ns:
                            pump.request_device_confirmation(sampled_ns)
            _wrote()
        except (AttributeError, TypeError, ValueError) as exc:
            record_degradation("broadcast_consumers", exc, severity="debug",
                               action="perception did not take the broadcast")

    # No memory consumer. There was one, and it appended a bounded trace to an
    # attribute on the workspace that nothing anywhere reads — a writer with no
    # reader, inside the file written to remove writers with no readers. What
    # actually carries a broadcast into memory is `_remember_broadcast` in
    # `workspace_feed`, which writes the ignited winner into
    # `cognition.long_term_memory`, where recall and the memory domain both
    # look. A processor that writes where its destination cannot look is a
    # processor that does not count.
    for name, consumer in (
        ("recurrent_cognition", to_recurrent_cognition),
        ("self_model", to_self_model),
        ("affect", to_affect),
        ("deliberation", to_deliberation),
        ("perception", to_perception),
    ):
        try:
            workspace.register_processor(_counted(name, consumer))
            registered.append(name)
        except (AttributeError, TypeError) as exc:
            logger.warning("broadcast consumer %s not registered: %s", name, exc)
    return registered
