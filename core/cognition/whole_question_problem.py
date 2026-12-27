"""A shared native surface for pure readers that account for the whole question."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class WholeQuestionProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=4096)


def work_whole_question(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Rebind the original wording and rerun the one specialist that can settle it."""
    from core.cognition.dialogue_contrast import asked_about_dialogue_contrast
    from core.cognition.stated_event_order import asked_of_event_order
    from core.cognition.stated_quantities import asked_about_quantities
    from core.cognition.stated_routes import asked_for_route
    from core.cognition.stated_samples import asked_about_sample
    from core.cognition.what_is_asked_of_words import asked_of_stated_alphabet
    from core.cognition.when_it_is_free import asked_when_free

    inputs = {key: value for key, value in given.items() if key != "within_s"}
    text = WholeQuestionProblem.model_validate(inputs).text
    available = (
        ("letter order", asked_of_stated_alphabet),
        ("routes through stated connections", asked_for_route),
        ("exact quantity relations", asked_about_quantities),
        ("event precedences", asked_of_event_order),
        ("attributed dialogue contrast", asked_about_dialogue_contrast),
        ("counting samples from a stated inventory", asked_about_sample),
        ("shared availability", asked_when_free),
    )
    matches = [(name, result) for name, read in available
               if (result := read(text)) is not None and len(result.answers) == 1]
    if len(matches) != 1:
        raise ValueError("The complete wording does not select one supported problem.")
    (name, result), = matches
    ((start, stop), answer), = result.answers
    asked = text[start:stop].strip().rstrip("?.!")
    return asked, answer, result.how, {
        "status": "proved", "reading": name, "question_span": [start, stop],
    }


def read_whole_question(text: str) -> dict[str, str] | None:
    try:
        work_whole_question({"text": text})
    except ValueError:
        return None
    return {"text": text}
