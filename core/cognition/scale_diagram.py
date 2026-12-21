"""Scale comparisons rendered as data in the conversation."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from fractions import Fraction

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
        raise ValueError("positive radii and non-overlapping discs are required")
    return {
        "title": title, "caption": caption, "basis": "computed", "scale": "equal", "interactive": False,
        "axes": [f"Distance ({unit})", f"Distance ({unit})"],
        "series": [
            {"label": names[0], "mode": "circle", "points": [[0, 0]], "radius": float(first)},
            {"label": names[1], "mode": "circle", "points": [[float(separation), 0]], "radius": float(second)},
            {"label": "Surface-to-surface gap", "mode": "line",
             "points": [[float(first), 0], [float(separation - second), 0]]},
        ],
    }


def might_continue_scale_diagram(said: str) -> bool:
    text = " ".join(said.split())
    return bool(_ORBIT_CONTINUATION.fullmatch(text) or _CORRECTION.fullmatch(text))


def earth_moon_view(said: str, previous: Sequence[tuple[str, str]] = ()) -> str | None:
    """Resolve the physical comparison, with orbit follow-ups tied to people's own turns."""
    text = " ".join(said.split())
    if _EARTH_MOON_SIZE.fullmatch(text):
        return "size"
    if _EARTH_MOON_DISTANCE.fullmatch(text):
        return "distance"
    if _CORRECTION.fullmatch(text) and previous and "aura-plot" not in previous[-1][1]:
        text = " ".join(previous[-1][0].split())
        if _EARTH_MOON_DISTANCE.fullmatch(text):
            return "distance"
        if _EARTH_MOON_SIZE.fullmatch(text):
            return "size"
        previous = previous[:-1]
    if (_ORBIT_CONTINUATION.fullmatch(text) and previous
            and (_EARTH_MOON_SIZE.fullmatch(" ".join(previous[-1][0].split()))
                 or _EARTH_MOON_DISTANCE.fullmatch(" ".join(previous[-1][0].split())))
            and re.search(r"\borbit[- ]scale\b", previous[-1][1], re.IGNORECASE)):
        return "distance"
    return None


def earth_moon_diagram(view: str) -> tuple[str, dict]:
    earth, moon = Fraction(6371), Fraction("1737.4")
    separation = Fraction(384400)
    orbit = view == "distance"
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
    if orbit:
        gap = separation - earth - moon
        explanation += (
            f" At their average separation, the gap between their surfaces is about "
            f"**{float(gap):,.0f} km**, or **{float(gap / (2 * moon)):.0f} Moon diameters**."
        )
    else:
        explanation += " An orbit-scale diagram would show the average distance using that same scale."
    # Build fences without exposing any part of the data as raw HTML.
    fence = chr(96) * 3
    explanation += (
        f"\n\n{fence}aura-plot\n{json.dumps(plot, separators=(',', ':'))}\n{fence}"
        "\n\n[NASA size comparison](https://science.nasa.gov/moon/by-the-numbers/)"
        " · [NASA lunar distance and mean lunar radius](https://science.nasa.gov/wp-content/uploads/2023/05/ladee-press-kit-08292013.pdf#page=6)"
    )
    return explanation, plot
