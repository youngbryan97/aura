"""Whether a reply claims a body or a human past for her, read beside what was asked for.

``ontology_grounding`` reads the words of the reply. "I was raised in a fishing village" is a false claim where she speaks for herself, and it
is right in a story somebody asked for, whose narrator says it. This puts the two readings together for the checks that stop a reply.
"""
from __future__ import annotations

from dataclasses import replace

from core.conversation import ontology_grounding
from core.conversation.ontology_grounding import OntologyGroundingStatus, OntologyGroundingViolation
from core.language.a_text_asked_for import speaks_for_another

__all__ = ["claims_a_body_or_a_past"]


def claims_a_body_or_a_past(text: object, *, prompt: object = "", complete: bool = True,
                            names_what_she_was_shown: bool = False) -> OntologyGroundingViolation:
    """What ``ontology_grounding`` finds in ``text``, let pass where ``prompt`` asks for a text whose "I" is somebody else's."""
    found = ontology_grounding.detect_unsupported_embodiment_claim(
        text, prompt=prompt, complete=complete, names_what_she_was_shown=names_what_she_was_shown)
    if found.status is OntologyGroundingStatus.VIOLATION and speaks_for_another(str(prompt or "")):
        return replace(found, ok=True, status=OntologyGroundingStatus.PASS,
                       evidence=(*found.evidence, "said_in_a_text_that_was_asked_for"))
    return found
