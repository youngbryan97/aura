"""Every number a drawing is allowed to show, and where it came from.

A :class:`Finding` is one computed quantity together with the formula that
produced it, the inputs that went in, the reference the formula came from,
and a sentence a reader without an engineering degree can act on. Nothing
else may reach a drawing. A callout that cannot name the finding behind its
number does not render, which is the whole reason this package exists: the
cortex can propose a design, and it cannot state a result.

Analyses are registered functions over a :class:`~core.engineering.model.Design`.
Each declares the domains it applies to and returns whatever it can compute
from what the model holds. An analysis that lacks an input says so and
returns nothing rather than assuming a value, because an assumed input is
the same failure as a generated number with one more step in front of it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from core.engineering.analysis.findings import (
    ANALYSES,
    Analysis,
    AnalysisInputMissing,
    Finding,
    quantify,
    register,
)

__all__ = [
    "Finding",
    "Analysis",
    "register",
    "ANALYSES",
    "run_analyses",
    "findings_by_id",
    "AnalysisInputMissing",
    "quantify",
]


def run_analyses(design: Any, *, only: tuple[str, ...] = ()) -> tuple[Finding, ...]:
    """Run every registered analysis that has what it needs.

    An analysis that raises :class:`AnalysisInputMissing` is skipped, because
    a design in progress is missing inputs by definition. Any other exception
    is a defect in the analysis and is recorded as a degradation rather than
    swallowed, so a broken calculation is visible instead of quietly absent.
    """
    from core.runtime.errors import record_degradation

    wanted = set(only) if only else None
    results: list[Finding] = []
    for key, analysis in ANALYSES.items():
        if wanted is not None and key not in wanted:
            continue
        try:
            produced = list(analysis.run(design))
        except AnalysisInputMissing:
            continue
        except (ValueError, TypeError, KeyError, ZeroDivisionError, ArithmeticError) as exc:
            record_degradation(
                "engineering.analysis",
                exc,
                action=f"analysis {key} failed on design {getattr(design, 'name', '?')!r}",
            )
            continue
        results.extend(produced)
    # A stable order keeps two runs of the same design byte-identical, which
    # is what lets a drawing be compared with the one from last week.
    return tuple(sorted(results, key=lambda f: (f.subject, f.id)))


def findings_by_id(findings: Iterable[Finding]) -> dict[str, Finding]:
    return {finding.id: finding for finding in findings}


# Importing the modules is what registers them. Each takes Finding and register from findings.py, so none imports this
# package back.
from core.engineering.analysis import (  # noqa: E402,F401
    conservation,
    controls,
    electrical,
    fluids,
    margins,
    mass,
    motion,
    process,
    structures,
    thermal,
)
