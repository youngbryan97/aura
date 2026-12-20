"""What her model is given can be left out for one turn, so what it does to her replies is measured on her own model."""
from __future__ import annotations

import contextvars

from core.brain import aura_persona
from core.brain.aura_persona import (
    PROMPT_PARTS,
    as_measured,
    leave_out,
    left_out,
    this_turn_is_a_measurement,
)

def test_leaving_out_is_for_the_turn_that_asked_and_marks_it_a_measurement():
    def a_measured_turn():
        assert leave_out(["state", "anchor"]) == frozenset({"state"}) <= PROMPT_PARTS
        return left_out(), this_turn_is_a_measurement()

    parts, measured = contextvars.copy_context().run(a_measured_turn)
    assert parts == frozenset({"state"}) and measured
    assert left_out() == frozenset() and not this_turn_is_a_measurement()


def test_a_part_named_in_the_environment_stays_out(monkeypatch):
    monkeypatch.setenv("AURA_PROMPT_LEAVE_OUT", "state, examples")
    assert left_out() == frozenset({"state"})
    assert not aura_persona.this_turn_is_a_measurement()


def test_a_measurement_turn_meets_its_question_without_the_turns_before_it(caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="Aura.Persona")
    messages = [
        {"role": "system", "content": "private frame text"},
        {"role": "user", "content": "an earlier probe"},
        {"role": "assistant", "content": "an earlier arm's answer"},
        {"role": "user", "content": "Why do limpets come back to the same scar?"},
    ]
    assert as_measured(messages) is messages

    def measured():
        leave_out([], measurement=True)
        return as_measured(messages)

    fresh = contextvars.copy_context().run(measured)
    assert fresh == [messages[0], messages[-1]]
    reports = [record for record in caplog.records if record.name == "Aura.Persona"]
    assert len(reports) == 1 and reports[0].levelno == logging.DEBUG
    assert "private frame text" not in reports[0].getMessage()
    assert "digest=" in reports[0].getMessage()


def test_everything_gives_the_model_the_message_and_nothing_else():
    messages = [
        {"role": "system", "content": "You are Aura Luna. You have strong opinions."},
        {"role": "user", "content": "an earlier probe"},
        {"role": "user", "content": "Why do limpets come back to the same scar?"},
    ]

    def measured():
        leave_out(["everything"], measurement=True)
        return as_measured(messages)

    assert contextvars.copy_context().run(measured) == [messages[-1]]
