"""Confirm a checked number phrase reaches the existing typed argument solver."""
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from core.cognition.semantic_argument_options import evaluate_mathematical_argument
from core.cognition.what_each_input_is import ArgumentComputations, held_in, what_each_input_is

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class Sampling(BaseModel):
    sample_count: Annotated[int, Field(ge=2, le=100)]


_PREFIX = "Set the sample count to "


def _custody(phrase):
    request = _PREFIX + phrase
    span = len(_PREFIX), len(request)
    return request, ArgumentComputations("request:math", ("owner", "session"), 7, mathematical_spans=(span,))


def test_a_composed_numeric_phrase_fills_the_registered_type_with_its_own_receipt():
    request, custody = _custody("the square of the sum of the solutions of $x^2-7x+12=0$")
    result = what_each_input_is(Sampling, held_in(request), said=request, computations=custody,
                                near=lambda _, fields: dict.fromkeys(fields, 6.0))
    assert result.ready and result.given == {"sample_count": 49}
    basis = result.came_from["sample_count"]
    assert request[slice(*basis.at)] == request[len(_PREFIX):]
    assert basis.computation.character_span == custody.mathematical_spans[0]
    assert basis.computation.referent.scope == custody.scope
    assert len(basis.computation.floor_execution_digest) == 64


def test_a_checked_value_outside_the_parameter_limits_cannot_bind():
    request, custody = _custody("the largest solution of $x^2=10201$")
    result = what_each_input_is(Sampling, held_in(request), said=request, computations=custody,
                                near=lambda _, fields: dict.fromkeys(fields, 6.0))
    assert not result.ready and not result.given


@pytest.mark.parametrize("phrase", [
    "the value of $x$",
    "the square of the sum of the solutions of $x^2-7x+12=0$ and email it",
    "the value of $x/x$",
    "the sum of the roots of $x^2=4$; discard the rest",
])
def test_partial_or_undefined_number_phrases_leave_the_argument_open(phrase):
    request, custody = _custody(phrase)
    with pytest.raises(ValueError):
        evaluate_mathematical_argument(request, source_id=custody.source,
                                       character_span=custody.mathematical_spans[0],
                                       scope=custody.scope, tick=custody.tick)
