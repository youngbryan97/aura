"""What each person has come to be to her, from what passed between them.

One record for the whole of her. Until 22 December 2026 two engines each kept
an empty one: her stakes read the container's, her heartbeat read the
integrator's, and nothing that ran ever wrote to either. News about somebody
she had talked with for weeks was appraised as news about a stranger.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict
from typing import Deque, Dict, List, Any

from core.self.what_came_before import keep_across_stages

from .maths import clamp
from .types import AttachmentEvent

#: The newest events kept as evidence. What they came to is in each person's state.
_EVIDENCE_KEPT = 256


@dataclass
class AttachmentState:
    person_key: str
    trust: float = 0.50
    care: float = 0.00
    familiarity: float = 0.00
    rupture: float = 0.00
    repair_history: float = 0.00
    attachment: float = 0.00
    last_evidence_id: str = ""
    #: Messages of theirs she has heard, and how much warmth and hostility to her they held in all.
    heard: int = 0
    warm: float = 0.0
    hostile: float = 0.0

    def earned_trust(self) -> float:
        """The part of what they showed her that was warm, from an even start: a Beta mean over a uniform prior."""
        return (1.0 + self.warm) / (2.0 + self.warm + self.hostile)

    def known(self) -> float:
        """How far what she expects of them rests on having heard them, against that same start."""
        return self.heard / (self.heard + 2.0)

    def recalc(self) -> None:
        self.attachment = clamp(
            0.30 * self.trust +
            0.30 * self.care +
            0.25 * self.familiarity +
            0.15 * self.repair_history -
            0.25 * self.rupture
        )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

class AttachmentSystem:
    """
    Evidence-locked bond machinery.

    It turns relationship events into action-relevant internal state.
    """
    def __init__(self) -> None:
        self.people: Dict[str, AttachmentState] = {}
        self.events: Deque[Dict[str, Any]] = deque(maxlen=_EVIDENCE_KEPT)

    def state_for(self, person_key: str) -> AttachmentState:
        return self.people.setdefault(person_key, AttachmentState(person_key=person_key))

    def record(self, event: AttachmentEvent) -> AttachmentState:
        if not event.evidence_id:
            raise ValueError("AttachmentEvent requires evidence_id")
        state = self.state_for(event.person_key)
        state.trust = clamp(state.trust + event.trust_delta - 0.35 * event.rupture_delta + 0.20 * event.repair_delta)
        state.care = clamp(state.care + event.care_delta + 0.10 * event.repair_delta)
        state.familiarity = clamp(state.familiarity + event.familiarity_delta)
        state.rupture = clamp(state.rupture + event.rupture_delta - event.repair_delta)
        state.repair_history = clamp(state.repair_history + event.repair_delta)
        state.last_evidence_id = event.evidence_id
        state.recalc()
        self.events.append(asdict(event))
        return state

    def heard(
        self, person_key: str, *, evidence_id: str, warmth: float, hostility: float, care: float | None = None,
    ) -> AttachmentState:
        """A message of theirs, by what her reader found in it toward her.

        Trust moves with the warmth and hostility shown, and a message that
        shows neither leaves it alone. Hostility opens a rupture by as much as
        she had trusted them, and warmth mends that share of what is open.
        `care` is what she gives them of her own turns, where she knows it
        (core/conation/what_she_cares_about.py).
        """
        state = self.state_for(person_key)
        trust, known = state.earned_trust(), state.known()
        state.heard += 1
        state.warm += clamp(warmth)
        state.hostile += clamp(hostility)
        return self.record(
            AttachmentEvent(
                person_key=person_key,
                kind="message",
                summary="",
                evidence_id=evidence_id,
                trust_delta=state.earned_trust() - trust,
                familiarity_delta=state.known() - known,
                care_delta=0.0 if care is None else care - state.care,
                rupture_delta=clamp(hostility) * trust,
                repair_delta=clamp(warmth) * state.rupture,
            )
        )

    def recent_evidence(self, person_key: str, limit: int = 5) -> List[Dict[str, Any]]:
        return [dict(e) for e in self.events if e["person_key"] == person_key][-limit:]


#: Made at import, so a fork carries it, and kept across her restarts along her own line.
_LEDGER: AttachmentSystem = AttachmentSystem()
keep_across_stages(__name__, "_LEDGER")


def get_attachments() -> AttachmentSystem:
    return _LEDGER


def reset_for_test() -> None:
    global _LEDGER
    _LEDGER = AttachmentSystem()
