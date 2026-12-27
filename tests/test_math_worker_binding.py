"""An answer can only be delivered against the ordinary words that were read."""
from copy import deepcopy

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics
from core.cognition.worked_apart import Worked, worked_apart

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.asyncio
async def test_worker_cannot_use_tokens_from_a_different_question(monkeypatch):
    from core.runtime import subprocess_gateway

    def should_not_spawn():
        raise AssertionError("a substituted parse reached worker execution")

    given = read_mathematics("Find $2+3$.")
    assert given and binds_to_its_words(given)
    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", should_not_spawn)
    replaced = {**given, "text": "Find $8*7$."}
    assert await worked_apart("mathematics in words", replaced, within_s=6) is None
    assert await worked_apart("mathematics in words", {**given, "text": "Never find $2+3$."}, within_s=6) is None
    edited = deepcopy(given)
    edited["sentences"][0][0]["lemma"] = "solve"
    assert await worked_apart("mathematics in words", edited, within_s=6) is None


@pytest.mark.asyncio
async def test_real_worker_runs_the_checked_parse_and_returns_its_source():
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_request, work_out_native_problem

    text = "Given $q=6$, find $q^2$."
    given = read_mathematics(text)
    assert given
    result = await worked_apart("mathematics in words", given, within_s=10)
    assert isinstance(result, Worked)
    assert result.asked == text and result.answer == "36"
    notation = read_native_request(text, of_a_whole_field=True)
    assert notation
    native = await work_out_native_problem(notation, within_s=10, max_chars=OBSERVED_PROBLEM_CHARS)
    assert native and native.complete and native.backend == "mathematics in words"
    assert native.text.startswith("36.")
