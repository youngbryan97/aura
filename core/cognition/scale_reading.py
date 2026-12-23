"""Bind scattered length measurements to the two discs requested by name."""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from core.engineering.units import LENGTH, rational_unit_scale
from core.language.formal_clauses import formal_clauses

_NAME = r"[A-Za-z][A-Za-z0-9-]{0,29}"
_PAIR = rf"(?P<left>{_NAME}) and (?P<right>{_NAME})"
_DISC = r"(?:circle|disc|disk)"
_ASK = re.compile(
    rf"(?:please )?(?:(?:can|could|would) you )?(?:draw|plot|show|model|sketch) (?:me )?"
    rf"(?:(?:the )?{_DISC}s (?P<first>{_NAME}) and (?P<second>{_NAME})|"
    rf"{_PAIR} as {_DISC}s|(?:the |these |both |those )?(?:two )?{_DISC}s|them) to scale", re.I | re.ASCII,
)
_NUMBER = r"(?P<number>[0-9]{1,20}(?:[./][0-9]{1,20})?) ?(?P<unit>[A-Za-zµμ]{1,14})"
_SUBJECT = rf"(?:(?P<disc>{_DISC}) )?(?P<name>{_NAME})"
_PROPERTY = r"(?P<property>radius|diameter)"
_SIZE = (
    re.compile(rf"{_SUBJECT}(?:['’]s |,? |: )(?:has (?:a )?)?{_PROPERTY}(?: is| of|:| =)? {_NUMBER}", re.I),
    re.compile(rf"(?:the )?{_PROPERTY} of {_SUBJECT}(?: is|:| =)? {_NUMBER}", re.I),
    re.compile(rf"{_SUBJECT} is {_NUMBER} (?:across|in diameter)", re.I),
)
_DISTANCE = (
    re.compile(rf"(?:their |the )?cent(?:er|re)s(?: are|:)? {_NUMBER} apart", re.I),
    re.compile(rf"(?:the )?cent(?:er|re)[ -]to[ -]cent(?:er|re)(?: distance| separation)?(?: is|:| =)? {_NUMBER}", re.I),
    re.compile(rf"(?:the )?(?P<gap>surface[- ]to[- ]surface|edge[- ]to[- ]edge) gap(?: is|:| =)? {_NUMBER}", re.I),
    re.compile(rf"{_PAIR} are {_NUMBER} apart,? cent(?:er|re) to cent(?:er|re)", re.I),
)


@dataclass(frozen=True, slots=True)
class Size:
    name: str
    unit: str
    radius: Fraction
    disc: bool


def length_scale(unit: str) -> Fraction:
    # Expand written plurals only. Removing the 's' from a symbol like ms
    # would turn a time measurement into a length.
    if unit == "inches":
        unit = "inch"
    elif len(unit) >= 5 and unit.endswith("s"):
        unit = unit[:-1]
    scale, dimension = rational_unit_scale(unit)
    if dimension != LENGTH:
        raise ValueError(f"Expected a length, received {unit!r}.")
    return scale


def read_named_scale(text: str) -> dict | None:
    """Use the request's order. Unnamed drawings need two explicit circles."""
    if len(text) > 1024 or "scale" not in text.lower():
        return None
    clauses = formal_clauses(text, limit=4, lengths=True)
    if len(clauses) != 4:
        return None
    request = distance = None
    sizes: dict[str, Size] = {}
    for clause in clauses:
        words = clause.words
        if ask := _ASK.fullmatch(words):
            if request or clause.repairs:
                return None
            request = ask
            continue
        if clause.ending in {"?", "!"}:
            return None
        if gap := next((m for rule in _DISTANCE if (m := rule.fullmatch(words))), None):
            if distance:
                return None
            distance = gap
            continue
        size = next((m for rule in _SIZE if (m := rule.fullmatch(words))), None)
        if not size:
            return None
        name = size["name"]
        key = name.casefold()
        if key in sizes:
            return None
        measure = size.groupdict().get("property", "diameter").lower()
        try:
            radius = Fraction(size["number"]) / (2 if measure == "diameter" else 1)
        except (ValueError, ZeroDivisionError):
            return None
        sizes[key] = Size(name, size["unit"], radius, bool(size["disc"]))
    if not request or not distance or len(sizes) != 2:
        return None
    if distance.groupdict().get("left"):
        if {distance["left"].casefold(), distance["right"].casefold()} != sizes.keys():
            return None
    if request["first"] or request["left"]:
        keys = ((request["first"] or request["left"]).casefold(), (request["second"] or request["right"]).casefold())
        if set(keys) != sizes.keys():
            return None
    else:
        if not all(item.disc for item in sizes.values()):
            return None
        keys = tuple(sizes)
    objects = [sizes[key] for key in keys]
    separation = distance["number"]
    if distance.groupdict().get("gap"):
        # Centers are one radius beyond each end of the stated gap.
        try:
            unit = length_scale(distance["unit"])
            radii = sum(item.radius * length_scale(item.unit) for item in objects)
            separation = str(Fraction(separation) + radii / unit)
        except (KeyError, ValueError, ZeroDivisionError):
            return None
    return {
        "names": [item.name for item in objects],
        "radii": [str(item.radius) for item in objects],
        "size_units": [item.unit for item in objects],
        "separation": separation, "unit": distance["unit"],
    }
