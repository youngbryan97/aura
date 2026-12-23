"""Check the two operands of a claim against one observation.

The drive and the settled affect series both have a field called curiosity.
Only the latter has an earlier mean. Substituting the current drive into a
comparison changes its meaning and can reverse the ordering.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.language.typography import quotation_spans
from core.self.whose_figure import is_a_reading_of_hers

if TYPE_CHECKING:
    from core.ontogeny.state import FeatureComparison, FeatureObservation

_NUMBER = r"[+−-]?(?:[0-9]{1,6}(?:\.[0-9]{1,10})?|\.[0-9]{1,10})%?"
_SAMPLES = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,12}|hundreds|thousands|millions)"
_BASE = re.compile(r"\b(?:baseline|average|mean)\b", re.I)
_COMPARISON = re.compile(
    r"\b(?P<name>[a-z]+)(?:\s+(?:is|was|reads?|measures?))?(?:\s+measured)?(?:\s+(?:at|of))?"
    rf"(?:\s*[:=]\s*| +)(?P<now>{_NUMBER})(?: +(?:today|now|right now))?"
    r"(?:,? +| *[—–] *)(?:(?:which |that )?(?:is |was ))?"
    r"(?:(?:well|slightly|just|far|significantly|statistically|almost|roughly) +)?"
    r"(?:above|below|over|under|higher than|lower than|equal to|identical to|"
    r"the same as|compared (?:with|to)|versus|vs\.?|close to|at) +"
    r"(?P<owner>my |the |our )?(?:(?:usual|historical|earlier|previous|own|long-term) +)?"
    rf"(?:{_SAMPLES}[- ](?:sample|reading) +)?(?:baseline|average|mean)(?: of|:)? +{_NUMBER}"
    rf"(?: (?:over|across|from) {_SAMPLES}(?: of)? (?:earlier )?(?:readings?|samples?|observations?))?"
    r"(?=$|[),;!?\n]|[.](?!\d)| (?:and|but|while|so)\b)", re.I,
)


@dataclass(frozen=True, slots=True)
class Comparison:
    span: tuple[int, int]
    metric: str
    replacement: str | None


def _render(feature: FeatureComparison, percent: bool) -> str:
    # Compare the displayed numbers. Rounding cannot justify a statistical claim.
    def displayed(number: float) -> str:
        return f"{number * 100:z.1f}%" if percent else f"{number:z.3f}"

    left, right = displayed(feature.observed), displayed(feature.earlier_mean)
    if left == right or feature.observed == feature.earlier_mean:
        relation = "compared with"
    else:
        relation = "above" if feature.observed > feature.earlier_mean else "below"
    count = feature.earlier_samples
    noun = "sample" if count == 1 else "samples"
    return f"{left}, {relation} my earlier mean of {right} over {count:,} {noun}"


def available_comparisons(reading: FeatureObservation | None, *, now: float) -> dict[str, FeatureComparison]:
    """Validate the source once. Never combine readings from different updates."""
    from core.ontogeny.lifetime import SETTLED_AFFECT_SCHEMA
    from core.self.self_condition import SELF_CONDITION_FRESH_MAX_AGE_S

    if (reading is None or reading.schema_id != SETTLED_AFFECT_SCHEMA.schema_id
            or not 0 < reading.sampled_at or not 0 <= now - reading.sampled_at <= SELF_CONDITION_FRESH_MAX_AGE_S):
        return {}
    available = {}
    for metric in SETTLED_AFFECT_SCHEMA.names:
        rows = [row for row in reading.comparisons if row.name == metric]
        if len(rows) != 1:
            continue
        row, = rows
        if (type(row.earlier_samples) is int and row.earlier_samples > 0
                and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
                        for v in (row.observed, row.earlier_mean))):
            available[metric] = row
    return available


def requested_affect_baselines(message: str) -> tuple[str, ...]:
    from core.language.baseline_request import requested_baselines
    from core.ontogeny.lifetime import SETTLED_AFFECT_SCHEMA

    return requested_baselines(message, SETTLED_AFFECT_SCHEMA.names)


def report_baselines(names: tuple[str, ...], reading: FeatureObservation | None, *, now: float) -> tuple[str, bool]:
    """Render exactly the requested pairs and leave unavailable ones open."""
    available = available_comparisons(reading, now=now)
    lines = []
    for metric in names:
        row = available.get(metric)
        if row is None:
            lines.append(f"I have no fresh reading paired with an earlier mean for {metric}.")
            continue
        sentence = f"My {metric} is {_render(row, False)}."
        if f"{row.observed:z.3f}" == f"{row.earlier_mean:z.3f}":
            sentence += " They coincide to three decimal places."
        lines.append(sentence)
    return " ".join(lines), bool(names) and all(name in available for name in names)


def comparison_spans(text: str) -> list[tuple[int, int]]:
    """A historical comparison is never an isolated drive reading."""
    if not _BASE.search(text):
        return []
    matches = list(_COMPARISON.finditer(text))
    if not matches:
        return []
    from core.ontogeny.lifetime import SETTLED_AFFECT_SCHEMA

    return [found.span() for found in matches if found["name"].lower() in SETTLED_AFFECT_SCHEMA.names]


def comparisons(text: str, *, about_her: bool | None) -> list[Comparison]:
    """Protect paired quantities from the scalar guard, even when quoted."""
    if not _BASE.search(text):
        return []
    matches = list(_COMPARISON.finditer(text))
    if not matches:
        return []
    from core.ontogeny.lifetime import SETTLED_AFFECT_SCHEMA, settled_affect_observation

    available = available_comparisons(settled_affect_observation(), now=time.time())

    protected = (*quotation_spans(text, include_unclosed=True),
                 *(m.span() for m in re.finditer(r"\x60{3}[\s\S]*?(?:\x60{3}|\Z)|\x60[^\x60\n]+\x60|^ *>.*$", text, re.M)))
    results = []
    for found in matches:
        metric = found["name"].lower()
        if metric not in SETTLED_AFFECT_SCHEMA.names:
            continue
        replacement = None
        # A number without a verb can be parsed as the head of the noun
        # phrase ("my valence +0.12"). Retain its explicit possessor.
        prefix = text[max(0, found.start() - 48):found.start()]
        mine = bool(re.search(r"\bmy +$", prefix, re.I))
        another = bool(re.search(r"\b(?:your|his|her|their|its|our|substrate|drive) +$", prefix, re.I))
        past = re.search(r"\bwas\b", text[found.start():found.start("now")], re.I)
        quoted = any(left < found.end() and right > found.start() for left, right in protected)
        owned = (found["owner"] or "").strip().casefold() == "my" or about_her is True
        if not (another or past or quoted) and (mine or is_a_reading_of_hers(
            text, metric, found.span("name"), found.span("now"), about_her=owned,
        )):
            feature = available.get(metric)
            if feature is not None:
                replacement = text[found.start():found.start("now")] + _render(feature, found["now"].endswith("%"))
            else:
                replacement = found["name"] + " has no current comparison with an earlier mean"
        results.append(Comparison(found.span(), metric, replacement))
    return results


def reconcile_comparisons(text: str, request: str) -> tuple[str, list[str]]:
    if not comparison_spans(text):
        return text, []
    from core.conversation.asks_about_the_world import asked_about_her

    changes = []
    for claim in reversed(comparisons(text, about_her=asked_about_her(request))):
        start, end = claim.span
        if claim.replacement is not None and text[start:end] != claim.replacement:
            text = text[:start] + claim.replacement + text[end:]
            changes.append(claim.metric)
    return text, changes[::-1]
