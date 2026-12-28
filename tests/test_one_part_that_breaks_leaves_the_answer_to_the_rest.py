"""One of her parts that fails on a question says nothing about it, and the turn goes on.

27 December 2026: a year written after a unit was read as the unit raised to that power, the scale overflowed, and
the question came back as "the chat execution failed before an answer formed", though her library had not been asked yet.
"""
from __future__ import annotations

import asyncio

import pytest

from core.engineering.units import DimensionError, dimension_of
from core.reasoning.worked_by_a_formula import _is_a_unit
from interface.routes import chat_supporting_evidence as support

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("written", ["km 2023", "mm 2023", "kN/km 2023", "km^2023"])
def test_a_scale_no_number_can_hold_is_no_unit(written):
    with pytest.raises(DimensionError):
        dimension_of(written)
    assert not _is_a_unit(written)


@pytest.mark.parametrize("written", ["km", "km^2", "kg m^2 / s^3", "W/(m K)", "MPa"])
def test_a_unit_people_use_is_still_one(written):
    assert _is_a_unit(written)


def test_the_parts_after_one_that_breaks_are_still_asked(monkeypatch):
    asked: list[str] = []

    async def breaks(*_args, **_kwargs):
        raise OverflowError(34, "Result too large")

    def says(name):
        async def part(*_args, **_kwargs):
            asked.append(name)
        return part

    monkeypatch.setattr(support, "_record_what_she_works_out", breaks)
    monkeypatch.setattr(support, "_keep_what_a_reader_of_the_field_works_out", breaks)
    monkeypatch.setattr(support, "_keep_what_her_procedures_answer", says("procedures"))
    monkeypatch.setattr(support, "_keep_what_a_formula_works_out", breaks)
    monkeypatch.setattr(support, "keep_what_her_library_says", says("library"))
    asyncio.run(support.record_computational_support("Who won the Tour of the Isles, 412 km 2023?"))
    assert asked == ["procedures", "library"]


def test_a_turn_that_is_stopped_is_still_stopped(monkeypatch):
    async def stopped(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(support, "_record_what_she_works_out", stopped)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(support.record_computational_support("How long is it?"))
