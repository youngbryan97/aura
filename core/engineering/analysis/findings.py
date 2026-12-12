"""What every analysis is written in: a :class:`Finding`, the registry the analyses join, and the refusal of a bare number.

These were kept in the package's ``__init__``, which imported each analysis to register it while each analysis imported
these back from the package: a cycle the architecture gate reports. Each analysis now imports this module, and the package
imports it and them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from core.engineering.units import Q, Quantity

__all__ = ["ANALYSES", "Analysis", "AnalysisInputMissing", "Finding", "quantify", "register"]


class AnalysisInputMissing(LookupError):
    """An analysis needed a value the model does not carry."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One computed result, with everything needed to argue with it."""

    id: str
    name: str
    value: Quantity
    #: The formula as written in a textbook, so the arithmetic can be redone.
    formula: str = ""
    #: Every input by name, so the arithmetic can be redone with real numbers.
    inputs: dict[str, Quantity] = field(default_factory=dict)
    #: Where the formula comes from.
    method: str = ""
    #: What this means, for a reader who is not an engineer.
    plain: str = ""
    #: Which part, connection or subsystem this is about.
    subject: str = ""
    #: pass, fail, watch or none, when the finding settles something.
    verdict: str = ""
    #: How much room is left, as a ratio, when the finding has a limit.
    margin: float | None = None
    #: What to do about it, when the verdict is not a pass.
    advice: str = ""
    #: Assumptions the number rests on, named rather than buried.
    assumptions: tuple[str, ...] = ()

    def substituted(self) -> str:
        """The formula with the actual numbers in it."""
        if not self.inputs:
            return self.formula
        pieces = ", ".join(f"{k} = {v.text()}" for k, v in self.inputs.items())
        return f"{self.formula}   with {pieces}"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "value": self.value.to_dict(),
            "formula": self.formula,
            "substituted": self.substituted(),
            "inputs": {k: v.to_dict() for k, v in self.inputs.items()},
            "method": self.method,
            "plain": self.plain,
            "subject": self.subject,
            "assumptions": list(self.assumptions),
        }
        if self.verdict:
            out["verdict"] = self.verdict
        if self.margin is not None:
            out["margin"] = self.margin
        if self.advice:
            out["advice"] = self.advice
        return out


@dataclass(frozen=True, slots=True)
class Analysis:
    """One registered calculation over a design."""

    key: str
    name: str
    #: What this tells you, for the panel that lists available analyses.
    question: str
    run: Callable[[Any], Iterable[Finding]]
    domains: tuple[str, ...] = ()
    discipline: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "question": self.question,
            "domains": list(self.domains),
            "discipline": self.discipline,
        }


ANALYSES: dict[str, Analysis] = {}


def register(
    key: str,
    name: str,
    question: str,
    *,
    domains: tuple[str, ...] = (),
    discipline: str = "general",
) -> Callable[[Callable[[Any], Iterable[Finding]]], Callable[[Any], Iterable[Finding]]]:
    """Register one analysis so the runner and the panel both find it."""

    def decorate(
        function: Callable[[Any], Iterable[Finding]],
    ) -> Callable[[Any], Iterable[Finding]]:
        ANALYSES[key] = Analysis(
            key=key,
            name=name,
            question=question,
            run=function,
            domains=domains,
            discipline=discipline,
        )
        return function

    return decorate


def quantify(value: Any, unit: str = "") -> Quantity:
    """Coerce an input into a quantity, refusing a bare number with no unit."""
    if isinstance(value, Quantity):
        return value
    if value is None:
        raise AnalysisInputMissing("no value")
    return Q(value, unit)
