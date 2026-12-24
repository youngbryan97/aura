"""Learn from names supplied by an owner and replay against different names."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.learning.observed_procedure import (
    compare_checked_procedures,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

REPORT = """When badges are [juniper, lime, lime], handoff is [lime, lime, juniper].
handoff was [glow, reed] when badges were [reed, glow].
badges=[ecru, mauve, cobalt, cyan] -> handoff=[cyan, cobalt, mauve, ecru].
badges=[] -> handoff=[].
"""


def retain(source, *, priors=()):
    status, why, report = work_observed_procedure(source, "ledger", apply=False, prior_artifacts=priors)
    assert status == "checked", why
    assert verifies_observed_procedure_source(source, "ledger", report, apply=False, retained_artifact=None,
                                             prior_artifacts=priors)
    return json.loads(json.dumps(report))


def predict(report, source):
    status, why, result = work_observed_procedure(source, "probe", apply=True, retained_artifact=report)
    assert status == "checked", why
    assert verifies_observed_procedure_source(source, "probe", result, apply=True, retained_artifact=report)
    return result


def test_learning_from_named_lists_survives_changed_names_and_numeric_values():
    report = retain(REPORT)
    assert report["examples"]["object_names"] == [
        "juniper", "lime", "glow", "reed", "ecru", "mauve", "cobalt", "cyan",
    ]
    assert report["program"]["instructions"] == [["reversed_", [0]]]
    fresh = predict(report, 'badges=["spring tide", blue, blue, "two", "unit 7"]')
    assert fresh["result"] == ["unit 7", "two", "blue", "blue", "spring tide"]
    assert fresh["input_previously_checked"] is False
    collision = predict(report, "badges=[0, 1, 1]")
    assert collision["result"] == [1, 1, 0]
    assert collision["input_previously_checked"] is False
    assert predict(report, "badges=[juniper, lime, lime]")["input_previously_checked"] is True
    assert not verifies_observed_procedure_source(REPORT.replace("juniper", "spruce"), "ledger", report,
                                                 apply=False, retained_artifact=None)


def test_symbol_equality_can_feed_learned_integer_counts():
    source = """samples=[frost, moss, frost, frost] -> hits=3.
samples=[haze, dawn, dawn] -> hits=1.
samples=[roll, rub, roll, rub] -> hits=2.
samples=[ink, ink, ink, ink] -> hits=4.
"""
    report = retain(source)
    fresh = predict(report, "samples=[wheel, spoke, wheel, wheel, peg, wheel]")
    assert fresh["result"] == 4 and fresh["result_kind"] == "integer"


def test_comparison_gives_actual_names_in_its_counterexample():
    reversal = retain(REPORT)
    projection = retain("""\
badges=[moss, sand] -> handoff=[moss, sand].
badges=[jade, sand, jade] -> handoff=[jade, sand, jade].
badges=[rust] -> handoff=[rust].
badges=[] -> handoff=[].
""")
    status, why, evidence = compare_checked_procedures(reversal, projection)
    assert status == "checked", why
    assert evidence["counterexample"] == {
        "inputs": [["juniper", "lime", "lime"]],
        "left": ["lime", "lime", "juniper"],
        "right": ["juniper", "lime", "lime"],
    }


@pytest.mark.parametrize("source", [
    REPORT.replace("handoff=[cyan, cobalt, mauve, ecru]", "handoff=[cobalt, cyan, ecru, mauve]"),
    REPORT.replace("handoff=[cyan, cobalt, mauve, ecru]", "handoff=[outside, cobalt, mauve, ecru]"),
    REPORT.replace("badges=[ecru, mauve, cobalt, cyan]", "badges=[ecru, 7, cobalt, cyan]"),
    REPORT.replace("badges were [reed, glow]", "badges were [reed, [glow]]"),
    REPORT + "Then send the result.",
])
def test_every_observation_must_be_covered_without_refitting_the_held_out_rows(source):
    status, _, report = work_observed_procedure(source, "ledger", apply=False)
    assert status == "open" and "program" not in report


@pytest.mark.asyncio
async def test_owner_route_acquires_named_observations_and_replays_on_a_fresh_exchange(tmp_path, monkeypatch):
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
        message = chat.ChatRequest(message=words, session_id="object-study-" + uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert not reply["live_turn_contract"]["model_generation_used"]
        assert reply["status"] == "native_problem_checked", reply
        return reply["response"]

    retained = await ask("Learn and keep a procedure from these observations:\n" + REPORT)
    assert "distinct check cases" in retained
    answer = await ask("If the badges are [bronze, dag, glass, dag], what would the handoff be?")
    assert '["dag", "glass", "dag", "bronze"]' in answer and "prediction" in answer
