"""Where a request says its answer goes: "put your final answer within \\boxed{}".

A question that her own solvers settle is answered with no language model. Their answers were sent as the solver words them, and nothing
read where the request wanted them. On 23 December 2026, of 7,500 practice questions in mathematics that end with those words, about 60
were answered that way, and 5 of the answers were in the box.

A command with nothing between its braces is a place left open. Where the whole request comes to one value, the place is for that value.

A place may also be given by the words that go before the answer: "use the prefix \"The answer is:\"".
"""
from __future__ import annotations

import re

from core.language.typography import quotation_spans

__all__ = ["answer_in_its_place", "place_for_the_answer", "the_value", "what_stands_in_its_place", "words_before_the_answer"]

_LEFT_OPEN = re.compile(r"\\[A-Za-z]+\s*\{\s*\}")
_AN_EQUATION = re.compile(r"(?<![<>!=])=(?!=)")


def place_for_the_answer(request: str) -> str:
    """The one place ``request`` leaves open, as it writes it; "" where it leaves none, or more than one."""
    places = {re.sub(r"\s+", "", place) for place in _LEFT_OPEN.findall(request)}
    return places.pop() if len(places) == 1 else ""


def words_before_the_answer(request: str) -> str:
    """The words ``request`` quotes for her to put before the answer: "The answer is:". "" where it quotes none that end on a colon, or
    several and shows none of them, or more than one, with an answer behind it ("The answer is: 42")."""
    quoted = [request[start:end].strip("\"'“”‘’«» ") for start, end in quotation_spans(request)]
    leads = {one for one in quoted if one.endswith(":") and "\n" not in one}
    if len(leads) > 1:
        leads = {one for one in leads if any(other.startswith(one) and other != one for other in quoted)}
    return leads.pop() if len(leads) == 1 else ""


#: A last line that gives its answer after the words for it: "The answer is (F).", "ANSWER: 3 - shed".
_WORDS_THEN_ANSWER = re.compile(r"[\s*_`#>-]*(?P<words>[^\W_][^:\n]*?)[*_`]*(?:\s*:|\s+is\b\s*:?)[\s*_`]*(?P<given>[^\s*_`.].*)")


def _by_word(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.lower())) + " "


def answer_in_its_place(request: str, reply: str) -> int | None:
    """Where in ``reply`` its answer stands, in the place ``request`` gives for one: the braces it leaves open, filled, or a last
    line that begins with the request's own words for it ("finish with \"the answer is (X)\""). None where it is in neither."""
    place = place_for_the_answer(request)
    if place and (at := reply.rfind(place[:-1])) >= 0 and reply[at + len(place) - 1:].lstrip()[:1] not in ("", "}"):
        return at
    said = reply.rstrip()
    start = said.rfind("\n") + 1
    last = _WORDS_THEN_ANSWER.fullmatch(said[start:])
    return start if last is not None and start and _by_word(last["words"]) in _by_word(request) else None


def what_stands_in_its_place(request: str, reply: str) -> str:
    """What ``reply`` gives in the place ``request`` names for its answer: "(B)" for "The answer is: (B)." where the request quotes
    those words as the way to give it, or what is between the braces it leaves open. "" where the reply gives nothing there."""
    at = answer_in_its_place(request, reply)
    place = place_for_the_answer(request)
    if at is not None and place and reply.startswith(place[:-1], at):
        inside = reply[at + len(place) - 1:]
        depth = 1
        for end, mark in enumerate(inside):
            depth += (mark == "{") - (mark == "}")
            if not depth:
                return inside[:end].strip()
        return ""
    lines = reply.strip().splitlines()
    last = _WORDS_THEN_ANSWER.fullmatch(lines[-1]) if lines else None
    quoted = (request[start:end] for start, end in quotation_spans(request))
    if last is None or not any(_by_word(last["words"]) in _by_word(way) for way in quoted):
        return ""
    return last["given"].strip().strip("*_`").rstrip(".").strip()


def the_value(found: str) -> str | None:
    """"120" is a value, and so is what "f(11) = 149." says f(11) is. A sentence is none, nor is a list of several."""
    said = found.strip().removesuffix(".").strip()
    if len(sides := _AN_EQUATION.split(said)) == 2:
        said = sides[1].strip()
    if (one := re.fullmatch(r"\[([^\[\],]+)\]", said)) is not None:
        said = one[1].strip()
    return said if said and re.search(r"[\s,;:=]", said) is None else None
