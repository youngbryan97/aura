"""Transport a checked procedure to words without giving their numbering a meaning."""
import json
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.learning.labelled_sequences import result_kind
from core.learning.observed_procedure import (
    read_application_inputs,
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from core.learning.procedure_induction import Instruction, Program
from tests.test_observed_sequence_procedures import LOOKUP, REVERSE


def learn(text):
    status, reason, saved = work_observed_procedure(text, "notes", apply=False)
    assert status == "checked", reason
    return json.loads(json.dumps(saved))


def apply(saved, question):
    status, why, receipt = work_observed_procedure(question, "probe", apply=True, retained_artifact=saved)
    assert status == "checked", why
    assert verifies_observed_procedure_source(question, "probe", receipt, apply=True, retained_artifact=saved)
    assert receipt["input_previously_checked"] is False
    return receipt


def test_indexing_and_reordering_commute_with_every_renaming_of_four_labels():
    reverse, lookup = learn(REVERSE), learn(LOOKUP)
    for labels in permutations(["Mica", "Orchid", "Clay", "夜"]):
        sample = [*labels, labels[1]]
        order = apply(reverse, "trace marks=" + json.dumps(sample, ensure_ascii=False))
        assert order["result"] == sample[::-1] and order["result_kind"] == "sequence"
        assert len(set(order["renaming_checks"])) == 2
        picked = apply(lookup, f"pulse readings=[{', '.join(sample)}], sample slot=two")
        assert picked["result"] == labels[2] and picked["result_kind"] == "object"
    named = 'sample slot=1, pulse readings=["sable", "spring tide", "two"]'
    receipt = apply(lookup, named)
    assert receipt["result"] == "spring tide"
    assert not verifies_observed_procedure_source(
        named.replace("sable", "maple"), "probe", receipt, apply=True, retained_artifact=lookup,
    )
    receipt["renaming_checks"].reverse()
    assert not verifies_observed_procedure_source(named, "probe", receipt, apply=True, retained_artifact=lookup)


def test_counts_stay_numbers_even_when_they_coincide_with_a_code():
    count = learn("tags=[1, 2, 1] -> width=3. tags=[4, 1] -> width=2. "
                  "tags=[2, 6, 2, 0] -> width=4. tags=[] -> width=0.")
    result = apply(count, "tags=[reed, reed, sky, reed]")
    assert result["result_kind"] == "integer" and result["result"] == 4
    assert result_kind(Program(1, (Instruction("head", (0,)), Instruction("count_of", (0, 1)))),
                       (("blue", "blue"),)) == "integer"
    with pytest.raises(ValueError):
        result_kind(Program(1, (Instruction("head", (0,)), Instruction("neg", (1,)))), (("red",),))


def test_numeric_sorting_does_not_turn_an_arbitrary_dictionary_into_an_order():
    saved = learn("tags=[3, 1, 2] -> ordered=[1, 2, 3]. tags=[-3, 4, 0] -> ordered=[-3, 0, 4]. "
                  "tags=[7, 5, 7] -> ordered=[5, 7, 7]. tags=[5, 1] -> ordered=[1, 5].")
    for labels in ("tags=[reed, pine, ash]", 'tags=["Z", "A", "B"]'):
        status, detail, proof = work_observed_procedure(labels, "test", apply=True, retained_artifact=saved)
        assert status == "open" and "sorted_up" in detail and "result" not in proof


@pytest.mark.parametrize("question", [
    "tags=[oak, 1]", "tags=[1, two, oak]", "tags=[true, false]", "tags=[oak, ]",
    "tags=[oak, ash]. Then send it.", "tags=[ash] or [reed]", "tags=[oak, [reed]]",
    'tags=["a", 3]', 'tags=[""]', "tags=[oak], tags=[ash]", "tags=[oak, ash",
    "tags=[" + ", ".join(["oak"] * 65) + "]",
])
def test_incomplete_mixed_or_uncertain_lists_never_choose_inputs(question):
    with pytest.raises(ValueError):
        read_application_inputs(question)


@pytest.mark.asyncio
async def test_owner_route_replays_the_saved_numeric_rule_on_object_names(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(words):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id="nominal-" + uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert not reply["live_turn_contract"]["model_generation_used"]
        assert reply["status"] == "native_problem_checked", reply
        return reply["response"]

    await ask("Learn and keep a procedure from these observations:\n" + LOOKUP)
    answer = await ask('Apply the kept procedure for "selected pulse" to pulse readings=[cloud, dawn, sky], sample slot=1.')
    assert '"dawn"' in answer and "prediction" in answer
    fresh = await ask("If the pulse readings are [sun, halo, ring] and the sample slot is two, "
                      "what would the selected pulse be?")
    assert '"ring"' in fresh and "prediction" in fresh
