"""The rating scale a message asks to be answered on, and whether a reply answers on it.

A question that names its scale also names the shape of its answer. Asked how
she feels "from -1 (very bad) to 1 (very good)", a number on that scale is the
answer, and a check that wants the answer in words throws it away.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["answers_the_scale_it_was_asked_for", "asked_scale", "asks_for_a_rating", "what_the_ends_mean"]

#: A rating scale the person names: "from -1 (very bad) to 1 (very good)",
#: "on a scale of 1 to 10", "between 0 and 5", "a 0-10 scale".
_ASKED_SCALE_RE = re.compile(
    r"(?:\bfrom|\bscale\s+of|\bbetween)\s+([+\-−]?\d+(?:\.\d+)?)\s*(?:\([^)]{0,40}\)\s*)?"
    r"(?:to|and|-|–|—)\s*([+\-−]?\d+(?:\.\d+)?)"
    r"|\b([+\-−]?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*([+\-−]?\d+(?:\.\d+)?)\s+scale\b",
    re.IGNORECASE,
)
_ASKED_OUT_OF_RE = re.compile(r"\bout\s+of\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_REPLY_NUMBER_RE = re.compile(r"(?<![\w.])([+\-−]?(?:\d+(?:\.\d+)?|\.\d+))")


def asked_scale(prompt: Any) -> tuple[float, float] | None:
    """The rating scale a message asks to be answered on, low end first, or None."""
    text = str(prompt or "")
    found = _ASKED_SCALE_RE.search(text)
    if found:
        ends = [value for value in found.groups() if value is not None]
        try:
            low, high = sorted(float(value.replace("−", "-")) for value in ends[:2])
        # not a failure: ends that are not numbers do not make a scale.
        except ValueError:
            return None
        return (low, high) if low < high else None
    out_of = _ASKED_OUT_OF_RE.search(text)
    if out_of:
        high = float(out_of.group(1))
        return (0.0, high) if high > 0.0 else None
    return None


#: An end with what it means beside it: "-1 (very bad)", "10 being great", "1 = awful".
_WHAT_AN_END_MEANS_RE = re.compile(
    r"([+\-−]?\d+(?:\.\d+)?)\s*(?:\(([^)]{1,40})\)|(?:being|is|=|means|meaning)\s+([^,.;?!()]{1,40}?)(?=\s+(?:and|to)\s|[,.;?!()]|$))",
    re.IGNORECASE,
)


def what_the_ends_mean(prompt: Any, scale: tuple[float, float]) -> tuple[str, str]:
    """What the message says the low end and the high end of its scale stand for; "" for an end it says nothing of."""
    said = {float(number.replace("−", "-")): (inside or after).strip()
            for number, inside, after in _WHAT_AN_END_MEANS_RE.findall(str(prompt or ""))}
    return said.get(scale[0], ""), said.get(scale[1], "")


def answers_the_scale_it_was_asked_for(prompt: Any, reply_text: Any) -> bool:
    """Whether the reply gives a number on the scale the message asked for.

    Asked how she feels "from -1 (very bad) to 1 (very good)", her cortex
    answered in six or seven tokens on every arm of the reports experiment of
    24 September, and every answer was thrown away as a self-condition reply
    with no self-condition in it: the check wanted a first-person pronoun and a
    word such as "steady". The repair then put a sentence composed from her
    telemetry in its place, and that sentence was read as her report. A
    number on the scale the person named is the answer to the question.
    """
    scale = asked_scale(prompt)
    if scale is None:
        return False
    low, high = scale
    for match in _REPLY_NUMBER_RE.finditer(str(reply_text or "")):
        try:
            value = float(match.group(1).replace("−", "-"))
        except ValueError:
            continue
        if low <= value <= high:
            return True
    return False


#: What makes a named scale a request to answer on it. "Migrate from 1 to 5
#: replicas" names two numbers and asks for no placement between them.
_RATING_REQUEST_RE = re.compile(
    r"\b(?:rate|rating|rank|score|scored|scale|out\s+of)\b", re.IGNORECASE
)
#: Or the ends carry their meaning: "from -1 (very bad) to 1 (very good)" is a
#: rating scale because its ends are labelled, and a range of anything else is not.
_LABELLED_END_RE = re.compile(r"[+\-\u2212]?\d+(?:\.\d+)?\s*\([^)]{1,40}\)")


def asks_for_a_rating(prompt: Any) -> tuple[float, float] | None:
    """The scale a message asks to be answered ON, low end first, or None.

    `asked_scale` reads any two numbers joined by "from ... to"; this says
    whether the message asks for a placement between them. A reply that gives
    no number on a scale it was asked for has not answered the question, and
    that is a shortfall the person should see rather than a defect that costs
    them the reply.
    """
    text = str(prompt or "")
    scale = asked_scale(text)
    if scale is None:
        return None
    if _RATING_REQUEST_RE.search(text) or _LABELLED_END_RE.search(text):
        return scale
    return None
