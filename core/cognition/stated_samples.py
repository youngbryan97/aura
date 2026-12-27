"""Read an exact sampling problem from its inventory and requested event."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.reasoning.counting_samples import probability_of_sample
from core.utils.english_cardinals import read_spoken_integer, spoken_integer_spans

_AMOUNT = r"[0-9]{1,6}|[a-z]+(?:[- ][a-z]+){0,7}?"
_TERM = r"[^\W\d_]+(?:-[^\W\d_]+)*"
_KIND = rf"(?P<category>{_TERM}(?: {_TERM}){{0,2}}?) (?P<unit>{_TERM})"
_ITEMS = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.I)
_INVENTORY = re.compile(r"[a-z][\w -]{0,72}?\s+(?:contains(?: only)?|holds|consists of|has)\s+(?P<groups>.+)\.", re.I)
_GROUP = re.compile(_KIND, re.I)
_QUESTION = re.compile(
    rf"(?:if )?(?:i|we|you)\s+(?:draw|choose|pick|sample) (?P<count>{_AMOUNT}) (?P<unit>{_TERM}) "
    r"(?:uniformly )?at random (?P<mode>with|without) replacement,?\s+"
    r"what is the probability of (?:getting |drawing |choosing )?(?P<event>.+)\?",
    re.I,
)
_BOUND = re.compile(r"(?P<op>exactly|at least|at most|fewer than|more than) (?P<items>.+)", re.I)
_RESERVED = frozenset("and or if no either neither with without only may about another".split())


@dataclass(frozen=True, slots=True)
class SampleReading:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def _count(words: str) -> int | None:
    return int(words) if words.isascii() and words.isdigit() else read_spoken_integer(words)


def _unit(name: str) -> str:
    return name.casefold().removesuffix("s")


def _category(words: str) -> str:
    name = words.casefold()
    if _RESERVED.intersection(name.split()):
        raise ValueError("Each item needs one stated category.")
    return name


def _parts(text: str) -> list[str]:
    # Conjunctions inside a spoken integer are part of its value.
    values = spoken_integer_spans(text)
    breaks = [part.span() for part in _ITEMS.finditer(text)
              if not any(start <= part.start() and part.end() <= stop for start, stop, _ in values)]
    result, at = [], 0
    for start, stop in breaks:
        result.append(text[at:start])
        at = stop
    return [*result, text[at:]]


def _categorized(text: str, unit: str) -> tuple[str, int]:
    for split in reversed([match.start() for match in re.finditer(" ", text)]):
        if (count := _count(text[:split])) is None:
            continue
        group = _GROUP.fullmatch(text[split + 1:])
        if group and _unit(group["unit"]) == unit:
            return _category(group["category"]), count
    raise ValueError("The item needs an exact count, a category and the sample unit.")


def _populations(clause: str, unit: str) -> dict[str, int]:
    inventory = _INVENTORY.fullmatch(clause)
    if not inventory:
        raise ValueError("The problem needs the complete inventory.")
    counts = {}
    for listed in _parts(inventory["groups"]):
        category, count = _categorized(listed, unit)
        if category in counts or not 1 <= count <= 100_000:
            raise ValueError("Supply one positive count for each category.")
        counts[category] = count
    return counts


def _limits(event: str, draws: int, unit: str, categories: dict[str, int]) -> tuple[tuple[int, int], ...]:
    limits = dict.fromkeys(categories, (0, draws))
    for part in _parts(event):
        rule = _BOUND.fullmatch(part)
        if not rule:
            raise ValueError("Each condition must name the number of items in a stated category.")
        key, count = _categorized(rule["items"], unit)
        if key not in limits or count < 0:
            raise ValueError("The requested count and category must be defined.")
        low, high = limits[key]
        operation = rule["op"].casefold()
        if operation in {"at least", "more than", "exactly"}:
            low = max(low, count + (operation == "more than"))
        if operation in {"at most", "fewer than", "exactly"}:
            high = min(high, count - (operation == "fewer than"))
        limits[key] = low, high
    return tuple(limits.values())


def asked_about_sample(text: str) -> SampleReading | None:
    """Compute only a complete inventory, sampling mode, sample size and event."""
    if not 0 < len(text) <= 4096 or text.count("?") != 1:
        return None
    clauses = re.split(r"(?<=[.?])\s+", text.strip(), maxsplit=2)
    if len(clauses) != 2:
        return None
    question = next((part for part in clauses if part.endswith("?")), "")
    if not (read := _QUESTION.fullmatch(question)):
        return None
    unit, draws = _unit(read["unit"]), _count(read["count"])
    if draws is None or not 1 <= draws <= 64:
        return None
    replacement = read["mode"].casefold() == "with"
    try:
        counts = _populations(next(part for part in clauses if part != question), unit)
        bounds = _limits(read["event"], draws, unit, counts)
        if len(counts) < 2 or not replacement and draws > sum(counts.values()):
            return None
        impossible = any(low > high for low, high in bounds)
        if impossible:
            answer, how = "0", "The requested counts conflict for at least one category."
        else:
            probability, favorable, total = probability_of_sample(tuple(counts.values()), bounds, draws,
                                                                  replacement=replacement)
            answer = str(probability)
            how = f"{favorable} of the {total} equally likely samples satisfy the stated counts."
    except ValueError:
        return None
    at = text.index(question)
    return SampleReading((((at, at + len(question)), answer),), how)
