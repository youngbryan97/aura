"""Rebind a new question to the operator's premises, never the assistant's answer."""

from __future__ import annotations

from core.cognition.stated_labels import asked_about_labels
from core.cognition.stated_polynomials import PolynomialReading, _REQUEST, asked_about_polynomials
from core.cognition.stated_quantities import asked_about_quantities
from core.cognition.stated_references import statement_spans
from core.language.action_authority import action_source


def _quantities(original: str, current: str) -> str | None:
    if not current.endswith("?") or not _REQUEST.fullmatch(current[:-1]):
        return None
    if not action_source(current).allows(0, len(current)):
        return None
    prior = asked_about_quantities(original) or asked_about_polynomials(original)
    if prior is None or not prior.resolved:
        return None
    ((a, b), _), = prior.answers
    replacement = original[:a] + current + original[b:]
    retained = prior.derivation if isinstance(prior, PolynomialReading) else None
    new = asked_about_quantities(replacement) or asked_about_polynomials(replacement, prior=retained)
    if new is None:
        return None
    # No second premise may ride along in an apparent new question.
    ((i, j), _), = new.answers
    if (i, j) != (a, a + len(current)):
        return None
    certificate = getattr(new, "certificate", None)
    if certificate and not any(any(powers) for key in ("target", "denominator")
                               for powers, _ in certificate.get(key, ())):
        return None
    return replacement


def _classification(original: str, current: str) -> str | None:
    prior = asked_about_labels(original)
    if prior is None or not prior.resolved:
        return None
    ((a, b), _), = prior.answers
    premises = (original[:a] + " " + original[b:]).strip()
    replacement = premises + " " + current
    new = asked_about_labels(replacement)
    if new is None:
        return None
    before, after = prior.certificate, new.certificate
    if before["predicate"] != after["predicate"] or before["target"] == after["target"]:
        return None
    old_rows = before["relationships"]
    new_rows = after["relationships"][len(old_rows):]
    if len(before["labels"]) != len(after["labels"]):
        return None
    old_names = {value for row in old_rows for value in row["values"]}
    # An independent example can be added without changing the examples
    # from which the rule was learned. Cross-links need a new full reading.
    if new_rows:
        names = {value for row in new_rows for value in row["values"]}
        if old_names & names or after["target"] not in names:
            return None
        if not {row["relation"] for row in new_rows} <= {row["relation"] for row in old_rows}:
            return None
    if before["positive_pattern"] != after.get("positive_pattern"):
        return None
    return replacement


def continue_question(original: str, current: str) -> str | None:
    """Accept only a complete re-reading of the same quantity or label problem."""
    current = current.strip()
    if not 0 < len(original) <= 4096 or not 0 < len(current) <= 2048 or not current.endswith("?"):
        return None
    if (spans := statement_spans(current)) is None or not action_source(current).allows(*spans[-1]):
        return None
    return _quantities(original, current) or _classification(original, current)
