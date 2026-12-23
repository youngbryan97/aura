"""Scale comparisons rendered as data in the conversation."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.cognition.scale_reading import length_scale, read_named_scale, requested_scale_views

_MAGNITUDE = r"[0-9]+(?:[./][0-9]+)?"
type _ScaleNumber = Annotated[str, Field(min_length=1, max_length=64, pattern=f"^{_MAGNITUDE}$")]
type _LengthUnit = Annotated[str, Field(min_length=1, max_length=14, pattern=r"^[A-Za-zµμ]+$")]
type _ObjectLabel = Annotated[str, Field(min_length=1, max_length=50, pattern=r"\S")]

_WRITTEN_COMPARISON = re.compile(
    r"(?:please )?(?:(?:can|could|would) you )?(?:draw|plot) two circles to scale with "
    rf"(?P<measure>radii|diameters)(?: of)? (?P<first>{_MAGNITUDE})(?: ?(?P<first_unit>[A-Za-zµμ]+))? and "
    rf"(?P<second>{_MAGNITUDE}) ?(?P<second_unit>[A-Za-zµμ]+),? (?:with )?(?:their )?"
    rf"cent(?:er|re)s (?:are )?(?P<separation>{_MAGNITUDE}) ?(?P<unit>[A-Za-zµμ]+) apart[.!?]?",
    re.IGNORECASE,
)


class ScaleDiagram(BaseModel):
    """Two sizes in declared length units. The center distance sets the plot unit."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    radii: list[_ScaleNumber] | None = Field(default=None, min_length=2, max_length=2)
    diameters: list[_ScaleNumber] | None = Field(default=None, min_length=2, max_length=2)
    size_units: list[_LengthUnit] | None = Field(default=None, min_length=2, max_length=2)
    separation: _ScaleNumber
    unit: _LengthUnit
    names: list[_ObjectLabel] = Field(default_factory=lambda: ["First circle", "Second circle"],
                                      min_length=2, max_length=2)

    @model_validator(mode="after")
    def one_measure(self) -> Self:
        if (self.radii is None) == (self.diameters is None):
            raise ValueError("Supply either two radii or two diameters.")
        return self


def read_written_scale_comparison(said: str) -> dict | None:
    """A single trailing size unit applies to both circles. Preserve symbol case."""
    if len(said) > 1024:
        return None
    match = _WRITTEN_COMPARISON.fullmatch(" ".join(said.split()))
    if match is None:
        return read_named_scale(said)
    first_unit = match["first_unit"] or match["second_unit"]
    given = {
        match["measure"].lower(): [match["first"], match["second"]],
        "separation": match["separation"], "unit": match["unit"],
    }
    if first_unit != match["unit"] or match["second_unit"] != match["unit"]:
        given["size_units"] = [first_unit, match["second_unit"]]
    return given


def checked_scale_comparison(spec: ScaleDiagram) -> tuple[str, dict]:
    """Compute the gap and diameter ratio exactly, then serialize the diagram."""
    sizes = spec.radii if spec.radii is not None else spec.diameters
    assert sizes is not None  # Guaranteed by one_measure.
    units = spec.size_units or [spec.unit, spec.unit]
    divisor = length_scale(spec.unit) * (2 if spec.diameters is not None else 1)
    try:
        first, second = (
            Fraction(size) * length_scale(unit) / divisor
            for size, unit in zip(sizes, units, strict=True)
        )
        separation = Fraction(spec.separation)
    except ZeroDivisionError as exc:
        raise ValueError("Each dimension needs a nonzero denominator.") from exc
    first_name, second_name = spec.names
    plot = scale_comparison_plot(
        (first_name, second_name), (first, second), separation, unit=spec.unit, title="Circles to scale",
        caption="Both axes use the same scale. The diagram uses the supplied dimensions.",
    )
    gap = separation - first - second
    ratio = second / first
    facts = f"The surface gap is **{gap} {spec.unit}**. The second circle is **{ratio}** times the diameter of the first."
    return facts, {
        "status": "proved", "plot": plot,
        "radii": [str(first), str(second)], "separation": str(separation),
        "surface_gap": str(gap), "second_to_first_diameter_ratio": str(ratio), "unit": spec.unit,
    }

_EARTH_MOON_SIZE = re.compile(
    r"(?:how (?:big|large) is (?:the )?moon compared (?:to|with) (?:the )?earth\?\s*"
    r"(?:(?:could|can|would) you (?:model|draw|illustrate|diagram) (?:it|that)[?.!]?|"
    r"(?:please )?(?:model|draw|illustrate) (?:it|that)[?.!]?)"
    r"|(?:please )?(?:draw|model|show|illustrate) (?:me )?(?:the )?"
    r"(?:earth and (?:the )?moon|moon and (?:the )?earth) (?:side by side )?to scale[?.!]?)",
    re.IGNORECASE,
)
_EARTH_MOON_DISTANCE = re.compile(
    r"(?:(?:please )?(?:draw|show|model) (?:me )?|(?:can|could|would) you (?:draw|show|model) (?:me )?)"
    r"(?:an? |the )?(?:orbit[- ]scale )?(?:diagram|model) (?:of |showing )"
    r"(?:the )?(?:earth[-– ]moon (?:distance|separation)|earth and (?:the )?moon(?: to scale)?)[?.!]?",
    re.IGNORECASE,
)
_ORBIT_CONTINUATION = re.compile(
    r"(?:(?:sure|yes|okay)[,\s]+)?(?:i(?:['’]d| would) (?:love|like)|"
    r"(?:please )?(?:show|draw|add)(?: me)?) (?:the |an? )?orbit[- ]scale (?:diagram|version|model)[?.!]?",
    re.IGNORECASE,
)
_CORRECTION = re.compile(r"(?:that's |that’s )?not what i asked(?: for)?[!.]?", re.IGNORECASE)


def scale_comparison_plot(
    names: tuple[str, str], radii: tuple[Fraction, Fraction], separation: Fraction, *,
    unit: str, title: str, caption: str,
) -> dict:
    """Represent two discs and their center separation with one physical scale."""
    first, second = radii
    if min(first, second) <= 0 or separation < first + second:
        raise ValueError("The radii must be positive and the circles must not overlap.")
    if separation > 2**53 - 1:
        raise ValueError("The supplied dimensions exceed the chart's coordinate range.")
    left, right, distance = float(first), float(second), float(separation)
    gap_end = float(separation - second)
    # The client uses binary64. Keep ordering, distinct edges and any
    # positive gap intact across the conversion to chart coordinates.
    if (distance + min(left, right) == distance or gap_end >= distance
            or (first != second and left == right)
            or (separation > first + second and (gap_end <= left or distance <= left + right))):
        raise ValueError("The supplied dimensions exceed the chart's coordinate range.")
    return {
        "title": title, "caption": caption, "basis": "computed", "scale": "equal", "interactive": False,
        "axes": [f"Distance ({unit})", f"Distance ({unit})"],
        "series": [
            {"label": names[0], "mode": "circle", "points": [[0, 0]], "radius": left},
            {"label": names[1], "mode": "circle", "points": [[distance, 0]], "radius": right},
            {"label": "Surface-to-surface gap", "mode": "line",
             "points": [[left, 0], [gap_end, 0]]},
        ],
    }


def might_continue_scale_diagram(said: str) -> bool:
    text = " ".join(said.split())
    return bool(_ORBIT_CONTINUATION.fullmatch(text) or _CORRECTION.fullmatch(text))


def _reference_view(text: str) -> str | None:
    if _EARTH_MOON_SIZE.fullmatch(text):
        return "size"
    if _EARTH_MOON_DISTANCE.fullmatch(text):
        return "distance"
    request = requested_scale_views(text)
    if request and {name.casefold() for name in request.pair} == {"earth", "moon"}:
        return "both" if request.show_separation else "size"
    return None


def earth_moon_view(said: str, previous: Sequence[tuple[str, str]] = ()) -> str | None:
    """Resolve the physical comparison, with follow-ups tied to people's own turns."""
    text = " ".join(said.split())
    if view := _reference_view(text):
        return view
    if _CORRECTION.fullmatch(text) and previous and "aura-plot" not in previous[-1][1]:
        text = " ".join(previous[-1][0].split())
        if view := _reference_view(text):
            return view
        previous = previous[:-1]
    if (_ORBIT_CONTINUATION.fullmatch(text) and previous
            and _reference_view(" ".join(previous[-1][0].split()))
            and re.search(r"\borbit[- ]scale\b", previous[-1][1], re.IGNORECASE)):
        return "distance"
    return None


def earth_moon_diagram(view: str) -> tuple[str, dict]:
    if view not in {"size", "distance", "both"}:
        raise ValueError("Choose one physical view.")
    earth, moon = Fraction(6371), Fraction("1737.4")
    separation = Fraction(384400)
    orbit = view in {"distance", "both"}
    displayed = separation if orbit else earth + moon + 2400
    plot = scale_comparison_plot(
        ("Earth", "Moon"), (earth, moon), displayed, unit="km",
        title="Earth and Moon at average separation" if orbit else "Earth and Moon size comparison",
        caption=("Both bodies and the gap use the same scale. Centers are 384,400 km apart on average."
                 if orbit else "The two bodies use the same scale. The space between them is for comparison."),
    )
    if not orbit:
        plot["series"].pop()
    ratio = float(moon / earth) * 100
    explanation = (
        f"The Moon is **{ratio:.1f}% as wide** as Earth. Their approximate diameters are "
        f"**{float(2 * moon):,.1f} km** and **{2 * earth.numerator:,} km**, respectively."
    )
    overview = None
    if view == "both":
        _, overview = earth_moon_diagram("size")
        explanation += f"\n\n```aura-plot\n{json.dumps(overview, separators=(',', ':'))}\n```\n\n"
    if orbit:
        gap = separation - earth - moon
        explanation += (
            f" At their average separation, the gap between their surfaces is about "
            f"**{float(gap):,.0f} km**, or **{float(gap / (2 * moon)):.0f} Moon diameters**."
        )
    else:
        explanation += " An orbit-scale diagram would show the average distance using that same scale."
    explanation += (
        f"\n\n```aura-plot\n{json.dumps(plot, separators=(',', ':'))}\n```"
        "\n\n[NASA size comparison](https://science.nasa.gov/moon/by-the-numbers/)"
        " · [NASA lunar distance and mean lunar radius](https://science.nasa.gov/wp-content/uploads/2023/05/ladee-press-kit-08292013.pdf#page=6)"
    )
    return explanation, {"views": [overview, plot]} if overview else plot
