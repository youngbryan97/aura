"""A shared native surface for pure readers that account for the whole question."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class WholeQuestionProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=4096)


def work_whole_question(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Rebind the original wording and rerun the one specialist that can settle it."""
    from core.cognition.dialogue_contrast import asked_about_dialogue_contrast
    from core.cognition.stated_coordinates import asked_about_coordinates
    from core.cognition.stated_event_order import asked_of_event_order
    from core.cognition.stated_inequalities import asked_about_inequalities
    from core.cognition.stated_labels import asked_about_labels
    from core.cognition.stated_polynomials import asked_about_polynomials
    from core.cognition.stated_quantities import asked_about_quantities
    from core.cognition.stated_references import asked_from_stated_relations
    from core.cognition.stated_routes import asked_for_route
    from core.cognition.stated_samples import asked_about_sample
    from core.cognition.stated_strings import asked_about_strings
    from core.cognition.what_is_asked_of_words import asked_of_stated_alphabet
    from core.cognition.when_they_can_all_meet import asked_availability

    inputs = {key: value for key, value in given.items() if key != "within_s"}
    text = WholeQuestionProblem.model_validate(inputs).text
    available = (
        ("letter order", asked_of_stated_alphabet),
        ("routes through stated connections", asked_for_route),
        ("exact quantity relations", asked_about_quantities),
        ("polynomial consequences", asked_about_polynomials),
        ("planar coordinate relationships", asked_about_coordinates),
        ("exact linear bounds", asked_about_inequalities),
        ("event precedences", asked_of_event_order),
        ("attributed dialogue contrast", asked_about_dialogue_contrast),
        ("counting samples from a stated inventory", asked_about_sample),
        ("counting constrained sequences", asked_about_strings),
        ("shared availability", asked_availability),
        ("joining stated relationships", asked_from_stated_relations),
        ("inducing a relation from examples", asked_about_labels),
    )
    matches = [(name, result) for name, read in available
               if (result := read(text)) is not None and len(result.answers) == 1]
    if len(matches) != 1:
        raise ValueError("The complete wording does not select one supported problem.")
    (name, result), = matches
    ((start, stop), answer), = result.answers
    asked = text[start:stop].strip().rstrip("?.!")
    evidence = {
        "status": "proved" if getattr(result, "resolved", True) else "unresolved",
        "reading": name,
        "question_span": [start, stop],
    }
    if getattr(result, "source_support", None):
        evidence["source_support"] = [
            {"answer": output, "spans": [list(span) for span in spans]} for output, spans in result.source_support
        ]
    if getattr(result, "certificate", None):
        evidence["certificate"] = result.certificate
    return asked, answer, result.how, evidence


def read_whole_question(text: str) -> dict[str, str] | None:
    try:
        work_whole_question({"text": text})
    except ValueError:
        return None
    return {"text": text}


async def replay_with_resident_reader(
    given: Mapping[str, Any], *, within_s: float,
) -> tuple[str, str, str, dict[str, Any]]:
    """Reuse the loaded grammar under the same deadline and admission lease."""
    worker = asyncio.create_task(asyncio.to_thread(work_whole_question, given))
    try:
        return await asyncio.wait_for(asyncio.shield(worker), within_s)
    except (TimeoutError, asyncio.CancelledError):
        # A thread cannot be killed. Keep the lease until this bounded read
        # drains, then deliver the deadline or cancellation, never its result.
        cancelled = None
        while not worker.done():
            try:
                await asyncio.wait({worker})
            except asyncio.CancelledError as error:
                cancelled = error
        if not worker.cancelled():
            worker.exception()
        if cancelled is not None:
            raise cancelled
        raise
