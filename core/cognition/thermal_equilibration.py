"""Check an isolated two-reservoir heat exchange and sample its approach to equilibrium."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.runtime.chat_delivery_journal import canonical_request_hash

_THERMAL_REQUEST = re.compile(
    r"(?:(?:ok(?:ay)?|honestly|yes)[,.!]\s+)?"
    r"(?:(?:can|could|would) you\s+|i (?:want|would like) (?:to see you|you to)\s+)?"
    r"(?:please\s+)?(?:model|simulate|show me a model of)\s+"
    r"(?:the\s+)?(?P<subject>heat death(?: of the universe)?|thermal equilibration|thermal equilibrium)"
    r"(?:\s+please)?[.!?]?",
    re.IGNORECASE,
)


class ThermalEquilibration(BaseModel):
    """Positive constant heat capacities and a fixed fraction of the gap retained per step."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    initial_kelvin: list[int] = Field(default_factory=lambda: [400, 200], min_length=2, max_length=2)
    heat_capacity_j_per_k: list[int] = Field(default_factory=lambda: [1, 1], min_length=2, max_length=2)
    retention: list[int] = Field(default_factory=lambda: [1, 2], min_length=2, max_length=2)
    steps: int = Field(default=8, ge=1, le=48)
    framing: Literal["thermal_equilibration", "heat_death_illustration"] = "thermal_equilibration"

    @model_validator(mode="after")
    def _physical_inputs(self) -> ThermalEquilibration:
        if any(not 1 <= value <= 10**9 for value in (*self.initial_kelvin, *self.heat_capacity_j_per_k)):
            raise ValueError("Temperatures and heat capacities must be positive integers within the model input bound.")
        numerator, denominator = self.retention
        if not 0 <= numerator < denominator <= 10**6:
            raise ValueError("Each step must retain a nonnegative fraction strictly less than one.")
        return self


def read_thermal_request(said: str) -> dict[str, str] | None:
    """Recognize a complete direct request for a disclosed illustrative model."""
    if len(said) > 180 or (match := _THERMAL_REQUEST.fullmatch(said.strip())) is None:
        return None
    framing = "heat_death_illustration" if match["subject"].lower().startswith("heat death") else "thermal_equilibration"
    return {"framing": framing}


def check_thermal_equilibration(spec: ThermalEquilibration) -> dict:
    """Compare the closed form against incremental heat exchange with exact rationals."""
    initial_a, initial_b = spec.initial_kelvin
    capacity_a, capacity_b = spec.heat_capacity_j_per_k
    capacity = capacity_a + capacity_b
    total_energy = capacity_a * initial_a + capacity_b * initial_b
    equilibrium = Fraction(total_energy, capacity)
    retention = Fraction(*spec.retention)
    initial_gap = initial_a - initial_b
    a, b = Fraction(initial_a), Fraction(initial_b)
    states = []
    for step in range(spec.steps + 1):
        gap = initial_gap * retention**step
        expected_a = equilibrium + gap * capacity_b / capacity
        expected_b = equilibrium - gap * capacity_a / capacity
        if (a, b) != (expected_a, expected_b) or capacity_a * a + capacity_b * b != total_energy:
            raise ArithmeticError("The heat exchange and its closed form disagree.")
        states.append({"step": step, "a_kelvin": str(a), "b_kelvin": str(b), "gap_kelvin": str(abs(gap))})
        transfer = (a - b) * Fraction(capacity_a * capacity_b, capacity) * (1 - retention)
        a, b = a - transfer / capacity_a, b + transfer / capacity_b
    data = {
        "schema": "aura.thermal_equilibration.v1",
        "status": "proved",
        "inputs": spec.model_dump(mode="json"),
        "equilibrium_kelvin": str(equilibrium),
        "initial_temperature_gap_kelvin": abs(initial_gap),
        "total_model_energy_j": total_energy,
        "states": states,
        "checks": ["exact_energy_conservation", "closed_form_matches_incremental_exchange"],
        "physical_scope": "isolated reservoirs with constant heat capacities and a fixed fractional gap per step",
        "cosmic_time_modelled": False,
    }
    return {**data, "receipt_sha256": canonical_request_hash(data)}
