"""Check each interpretation of a finite integer predicate against its Floor program."""
from __future__ import annotations

import hashlib
import json

from core.cognition.the_floor_she_stands_on import (
    ENOUGH_STEPS, FloorResourceLimit, OutOfFuel, Stuck, _Meter, run, written_down,
)
from core.reasoning.quantified_integer_problem import _integer_predicate

_INTEGER_BITS = 4096


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _check_reading(
    domain: range, candidate: tuple[str, frozenset[int]], meter: _Meter,
) -> tuple[bytes, dict[str, str]]:
    if type(candidate) is not tuple or len(candidate) != 2:
        raise ValueError("Each reading needs a predicate and its expected members.")
    predicate, expected = candidate
    if (type(expected) is not frozenset or len(expected) > len(domain)
            or any(type(x) is not int or x not in domain for x in expected)):
        raise ValueError("Expected members must be integers in the supplied domain.")
    if type(predicate) is not str or len(predicate) > 4096 or "#" in predicate:
        raise ValueError("Each reading needs one complete bounded predicate.")
    program = _integer_predicate(predicate, "x")
    if program is None:
        raise ValueError("Unsupported integer predicate.")

    # Each byte is the Floor decision at domain.start + offset. Every reading
    # shares a single work budget, including readings that turn out equivalent.
    decisions = bytearray()
    for x in domain:
        result = run(program, (x,), meter=meter)
        if type(result) is not int or result not in (0, 1) or result != int(x in expected):
            raise ValueError(f"The Floor and the source reading disagree at x = {x}.")
        decisions.append(result)
    return bytes(decisions), {
        "predicate_sha256": hashlib.sha256(predicate.encode()).hexdigest(),
        "program_sha256": _digest(written_down(program)),
        "membership_sha256": hashlib.sha256(decisions).hexdigest(),
    }


def check_predicate_readings(
    low: int, high: int, candidates: tuple[tuple[str, frozenset[int]], ...],
) -> dict:
    """Group readings by exact membership and give the first point of disagreement."""
    if (type(low) is not int or type(high) is not int
            or max(low.bit_length(), high.bit_length()) > _INTEGER_BITS or not 1 <= high - low + 1 <= 512):
        raise ValueError("A predicate domain needs 1 to 512 consecutive bounded integers.")
    domain = range(low, high + 1)
    if type(candidates) is not tuple or not 1 <= len(candidates) <= 16 or len(candidates) * len(domain) > 2048:
        raise ValueError("Supply 1 to 16 readings with at most 2048 total input points.")

    meter = _Meter(ENOUGH_STEPS, integer_bits=_INTEGER_BITS)
    groups: dict[bytes, list[int]] = {}
    counts = []
    readings = []
    try:
        for index, candidate in enumerate(candidates):
            decisions, evidence = _check_reading(domain, candidate, meter)
            groups.setdefault(decisions, []).append(index)
            counts.append(decisions.count(1))
            readings.append(evidence)
    except (FloorResourceLimit, OutOfFuel, Stuck, RecursionError) as exc:
        raise ValueError("The Floor could not check every predicate on the entire domain.") from exc

    witness = next((x for x, values in zip(domain, zip(*groups), strict=True) if min(values) != max(values)), None)
    result = {
        "schema": "aura.predicate_equivalence.v1", "domain": [low, high],
        "classes": list(groups.values()), "counts": counts, "witness": witness,
        "readings": readings, "work": meter.used,
    }
    return {**result, "evidence_sha256": _digest(result)}
