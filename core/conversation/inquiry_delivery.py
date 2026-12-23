"""Keep a read-only inquiry's exact public output separate from a narrative answer."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from core.conversation.turn_evidence_custody import current_turn_evidence_custody

OBSERVED = "bound_inquiry_observed"
PARTIAL = "bound_inquiry_partial"
MAX_CHARS = 13_000
# Only these local dispositions can stand beside a delivered observation.
# In particular neither an adapter's error nor its status is source text.
_GAPS = {
    "timeout": "The search timed out.",
    "operation_not_reached": "The search did not run.",
    "operation_prerequisite_unmet": "A required earlier operation did not finish.",
    "operation_registration_changed": "The registration changed before the search.",
    "inquiry_registration_changed": "The source registration changed before the search.",
    "inquiry_source_unverified": "The requested source could not be verified.",
    "inquiry_unverified": "The search returned no confirmed result.",
    "operation_unverified": "The search returned no confirmed result.",
    "delivery_ambiguous": "The requested source could not confirm its result.",
}
MISSED = frozenset(_GAPS)


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def group_binding(answer: str, statuses: tuple[str, ...]) -> dict:
    """Only delivered observations count. Explicitly account for every other slot."""
    if (not 0 < len(answer) <= MAX_CHARS or not any(s in (OBSERVED, PARTIAL) for s in statuses)
            or not all(isinstance(s, str) and (s in MISSED or s in (OBSERVED, PARTIAL)) for s in statuses)):
        return {}
    return {"observation_delivery": {
        "status": OBSERVED if all(s == OBSERVED for s in statuses) else PARTIAL,
        "answer_sha256": digest(answer),
        "member_statuses": list(statuses),
        "requested": len(statuses),
    }}


def valid_group(answer: str, binding: dict) -> bool:
    delivery = binding["observation_delivery"]
    statuses = delivery.get("member_statuses")
    return (type(delivery.get("requested")) is int and isinstance(statuses, list)
            and group_binding(answer, tuple(statuses)) == binding)


@dataclass(frozen=True, slots=True)
class Excerpt:
    text: str
    statuses: tuple[str, ...]

    def binding(self, delivered: str) -> dict:
        if len(delivered) > MAX_CHARS or not delivered.startswith(self.text + "\n\n"):
            return {}
        binding = group_binding(delivered, self.statuses)
        if binding:
            binding["observation_delivery"].update(excerpt_sha256=digest(self.text), excerpt_end=len(self.text))
        return binding



def inquiry_excerpt(rows: tuple[dict, ...]) -> Excerpt | None:
    """All members must be attributable to one complete group of source reads."""
    custody = current_turn_evidence_custody()
    if not rows or custody is None:
        return None
    items = []
    statuses = []
    present = False
    for ordinal, row in enumerate(rows, 1):
        if row.get("inquiry_count") != len(rows) or row["ordinal"] != ordinal:
            return None
        status = row["status"]
        if status in {OBSERVED, PARTIAL}:
            key = row.get("observation_sha256")
            reading = custody.bound_source_text(key) if key else ""
            size = row.get("inquiry_length")
            if (not reading or digest(reading) != key or type(size) is not int or not 0 < size <= len(reading)
                    or row["complete"] != (status == OBSERVED)):
                return None
            material = reading[-size:]
            present = True
        elif status in MISSED and not row["complete"] and not row.get("observation_sha256"):
            material = _GAPS[status]
        else:
            return None
        items.append(f"**Search {ordinal}**\n\n{material}")
        statuses.append(status)
    block = "\n\n".join(items)
    return Excerpt(block, tuple(statuses)) if present and len(block) <= MAX_CHARS else None


def replay_excerpt(answer: str, delivery: dict[str, Any]) -> tuple[str, dict] | None:
    """Project just the checked part after the whole delivery has been verified."""
    end = delivery.get("excerpt_end")
    statuses = delivery.get("member_statuses")
    if (type(delivery.get("requested")) is not int or type(end) is not int or not 0 < end < len(answer) or answer[end:end + 2] != "\n\n"
            or not isinstance(statuses, list)):
        return None
    excerpt = Excerpt(answer[:end], tuple(statuses))
    if excerpt.binding(answer) != {"observation_delivery": delivery}:
        return None
    # The next delivery contains only this excerpt. No query, narrative
    # or operation parameters are available to a subsequent dispatch.
    return excerpt.text, group_binding(excerpt.text, excerpt.statuses)
