"""Two ways that both take a whole request exactly are no question for her mind: the one made for what it tells goes first."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.cognition.which_way_goes_first import made_for_it


def _way(name: str, *, exact: bool = True, form: object | None = None, field: bool = False) -> SimpleNamespace:
    return SimpleNamespace(name=name, exact_input=exact, input_form=form, of_a_whole_field=field)


FORM, READER, FIELD, SEARCH = _way("a form of its own", form=dict), _way("a reader of words"), _way("a whole field", form=dict, field=True), _way("a search", exact=False)


@pytest.mark.parametrize(("ready", "stay"), [
    ((READER, FORM), (FORM,)),
    ((FIELD, READER), (READER,)),
    ((FIELD, FORM, READER), (FORM,)),
    ((FIELD,), (FIELD,)),
    # Two of a kind are left for her mind to choose between, and so is a way that does not take the request exactly.
    ((READER, READER), (READER, READER)),
    ((SEARCH, READER, FIELD), (SEARCH, READER)),
    ((SEARCH,), (SEARCH,)),
    ((), ()),
])
def test_the_nearest_goes_first(ready, stay):
    assert made_for_it(ready) == list(stay)


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_", "way", "answer"), [
    ("Nell is older than Oren. Oren is older than Pia. Who is oldest? Answer with just the name.", "proving an order from comparisons", "Nell"),
    ("Let $f(x) = 2x + 3$. What is $f(5)$?", "working out what a definition gives", "13"),
])
async def test_a_request_two_of_her_ways_can_read_is_worked_out(request_, way, answer):
    import core.cognition.her_ways_of_thinking  # noqa: F401 - her ways are registered there
    from core.cognition.invoking_herself import Concern, available_ways, invoked

    concern = Concern(request_, "something to work out", task="a rehearsal", private=True, has_s=30.0, no_more_than="pure_compute")
    ready, _ = await asyncio.to_thread(available_ways, concern)
    assert len([one for one in ready if one.exact_input]) > 1
    came = await invoked(concern)
    assert came is not None and came.way == way and came.found.answer == answer
