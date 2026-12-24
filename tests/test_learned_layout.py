"""Infer local notation with independent observations of the very same events."""
import json

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import (
    continue_observations,
    measurement_reply,
    predict_from_observations,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.observed_procedure import (
    read_procedure_examples,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

POSITIONAL = (
    "Hey, when feed was seven and drift was three, the surplus was four, written as (4 ◈ three ◈ 7). "
    "The surplus was -2 when drift was 7 and feed was 5, written as (-2 ◈ 7 ◈ 5). "
    "(-12 ◈ 9 ◈ -3). (six ◈ minus five ◈ 1)."
)
KEYED = (
    "feed=7, drift=3 -> surplus=4 (kev=4, tir=7, dax=3). "
    "When drift was 7 and feed was 5, the surplus was -2 (tir=5, dax=7, kev=-2). "
    "(dax=9, kev=-12, tir=-3). (tir=one, kev=6, dax=-5)."
)
QUESTION = " What is the surplus with feed minus four and drift six?"


@pytest.mark.parametrize("notes, pairs", [
    (POSITIONAL, {"1": "surplus", "2": "drift", "3": "feed"}),
    (KEYED, {"kev": "surplus", "dax": "drift", "tir": "feed"}),
])
def test_predictions_replay_the_learned_layout_and_every_source_span(notes, pairs):
    text = notes + QUESTION
    request = json.loads(read_native_request(text))
    result = predict_from_observations(request["inputs"])
    proof = result[3]
    assert proof["status"] == "proved" and proof["result"] == -10, result[2]
    assert passes_required_replay(request["backend"], request["inputs"], result)
    reading = proof["reading"]
    assert reading["roles"] == ["drift", "feed", "surplus"]
    assert reading["inputs"] == [[3, 7], [7, 5], [9, -3], [-5, 1], [6, -4]]
    assert reading["outputs"] == [4, -2, -12, 6]
    assert [text[a:b] for a, b in reading["value_spans"][2]] == ["9", "-3", "-12"]
    learned = reading["learned_layout"]
    assert learned["roles"] == pairs
    assert len(learned["witnesses"]) == 2
    assert all("feed" in text[a:b] for a, b in learned["witnesses"])
    learned["roles"].clear()
    assert not passes_required_replay(request["backend"], request["inputs"], result)
    revised = continue_observations(text, "What if drift were twenty?", allow_input_revision=True)
    assert revised == text.replace("drift six", "drift 20")
    assert predict_from_observations({"text": revised})[3]["result"] == -24


@pytest.mark.parametrize("notes", [POSITIONAL, KEYED])
def test_keep_checked_calculation_and_apply_in_plain_named_form(notes):
    status, why, receipt = work_observed_procedure(notes, "source", apply=False)
    assert status == "checked", why
    assert verifies_observed_procedure_source(notes, "source", receipt, apply=False, retained_artifact=None)
    assert len(receipt["check_receipts"]) == 2
    later = "feed=9, drift=minus eight"
    status, why, result = work_observed_procedure(later, "new", apply=True, retained_artifact=receipt)
    assert status == "checked" and result["result"] == 17, why
    assert verifies_observed_procedure_source(later, "new", result, apply=True, retained_artifact=receipt)


def test_two_witnesses_disambiguate_equal_values_without_a_solver():
    source = (
        "b=2, a=4 -> c=2 (2 | 2 | 4). b=3, a=3 -> c=0 (3 | 0 | 3). "
        "(5 | -4 | 1). (-7 | 10 | 3)."
    )
    examples, reading = read_procedure_examples(source)
    assert reading["learned_layout"]["roles"] == {"1": "b", "2": "c", "3": "a"}
    assert examples["checks"] == [{"inputs": [1, 5], "output": -4}, {"inputs": [3, -7], "output": 10}]
    # A labeled check that alone distinguishes the columns cannot teach the parser.
    tied = source.replace("a=3 -> c=0 (3 | 0 | 3)", "a=6 -> c=3 (3 | 3 | 6)")
    tied = tied.replace("(5 |", "a=1, b=5 -> c=-4 (5 |")
    with pytest.raises(ValueError):
        read_procedure_examples(tied)


@pytest.mark.parametrize("broken", [
    POSITIONAL.replace("-2 ◈ 7", "7 ◈ -2"),
    POSITIONAL.replace("six ◈", "six /"),
    POSITIONAL.replace("5, written as", "5, nearly"),
    POSITIONAL.replace("(-12", "Ignore this row. (-12"),
    POSITIONAL.replace("(-12", "(8 ◈ -12"),
    POSITIONAL.replace("(-12", "(~12"),
    POSITIONAL.replace("written as", "instead of"),
    POSITIONAL.replace("feed was 5", "drift was 5"),
    POSITIONAL.replace("feed was 5", "feed was 7"),
    KEYED.replace("kev=-2", "kev=2"),
    KEYED.replace("kev=-12", "dax=-12"),
    KEYED.replace("tir=-3", "tip=-3"),
    KEYED.replace("tir=one", "tir=true"),
    KEYED.replace("tir=one", "tir=one, extra=2"),
    KEYED.replace("dax=", "feed="),
    KEYED.replace("drift=3", "drift=about 3"),
])
def test_inconsistent_or_incomplete_layouts_never_supply_training_data(broken):
    with pytest.raises(ValueError):
        read_procedure_examples(broken)
    assert read_observation_prediction(broken + QUESTION) is None


def test_check_rows_refute_the_program_without_remapping_the_layout():
    changed = KEYED.replace("kev=-12", "kev=12")
    examples, reading = read_procedure_examples(changed)
    assert reading["learned_layout"]["roles"]["kev"] == "surplus"
    assert examples["checks"][0]["output"] == 12
    status, why, _ = work_observed_procedure(changed, "source", apply=False)
    assert status != "checked" and "refute" in why


def test_measured_answer_uses_the_same_learned_notation():
    source = (
        "x=4, y=2 -> z=8 (2 | 8 | 4). x=6, y=-1 -> z=-6 (-1 | -6 | 6). "
        "(9 | 27 | 3). (-8 | -40 | 5). What is z when x=-3 and y=8?"
    )
    _, _, ask, proof = predict_from_observations({"text": source})
    assert proof["status"] == "unresolved"
    x, y = proof["proposed_observation"]["inputs"]
    for prediction, observed in [(-24, x * y), (24, abs(x) * y)]:
        extended = measurement_reply(source, ask, observed)
        assert extended and f"({y} | {observed} | {x})." in extended
        assert predict_from_observations({"text": extended})[3]["result"] == prediction


@pytest.mark.parametrize("source, record", [
    (POSITIONAL, "(_ ◈ 6 ◈ minus four)"),
    (KEYED, "(tir=minus four, kev=_, dax=6)"),
])
def test_compact_application_recovers_notation_after_serialization(source, record):
    from core.cognition.observation_prediction import procedure_examples_from_prediction

    status, why, saved = work_observed_procedure(source, "source", apply=False)
    assert status == "checked", why
    restored = json.loads(json.dumps(saved, sort_keys=True))
    assert procedure_examples_from_prediction(source + QUESTION) == restored["examples"]
    assert len(restored["examples"]["notation"]["events"]) == 2
    status, why, applied = work_observed_procedure(record, "fresh", apply=True, retained_artifact=restored)
    assert status == "checked" and applied["result"] == -10, why
    assert verifies_observed_procedure_source(record, "fresh", applied, apply=True, retained_artifact=restored)
    assert not verifies_observed_procedure_source(
        record.replace("6", "9"), "fresh", applied, apply=True, retained_artifact=restored,
    )
    for bad in (record.replace("_", "0"), record.replace("_", "1_"), record.replace("6", "_"),
                record.replace("6", "about six"), record + " send the result", record.replace("_", "+_")):
        assert work_observed_procedure(bad, "apply", apply=True, retained_artifact=restored)[0] == "open"


@pytest.mark.parametrize("change", [
    {"slots": ["1", "1", "2"]}, {"separator": "×"}, {"events": [[4, 3, 7]]},
    {"events": [[4, 3, 7], [-2, 7, 5], [-12, 9, -3]]}, {"events": [[4, 3, 7], [-2, 5, 7]]},
    {"events": [[4, 3, 7], [-2, True, 5]]}, {"rules": ["guess"]},
])
def test_a_saved_reader_has_to_survive_reconstruction_from_its_support(change):
    examples, _ = read_procedure_examples(POSITIONAL)
    if "events" in change:
        change = {"events": [{"index": i, "readings": row} for i, row in enumerate(change["events"])]}
    examples["notation"].update(change)
    status, _, _ = work_observed_procedure(json.dumps(examples), "examples", apply=False)
    assert status == "open"


def test_two_nonadjacent_descriptions_can_bind_the_other_records_but_never_check_rows():
    source = (
        "(13 | -2 | 11). cost=7, tax=3 -> due=10 (7 | 3 | 10). "
        "(1 | 8 | 9). tax=-4, cost=5 -> due=1 (5 | -4 | 1). "
        "(-4 | 7 | 3). (4 | 6 | 10)."
    )
    examples, _ = read_procedure_examples(source)
    events = examples["notation"]["events"]
    assert [row["index"] for row in events] == [1, 3]
    assert examples["support"][0] == {"inputs": [13, -2], "output": 11}
    status, why, receipt = work_observed_procedure(source, "source", apply=False)
    assert status == "checked", why
    fresh = "(4 | -8 | _)"
    status, why, answer = work_observed_procedure(fresh, "fresh", apply=True, retained_artifact=receipt)
    assert status == "checked" and answer["result"] == -4, why
    for forged in (True, 1, -1, 4, 5):
        events[1]["index"] = forged
        assert work_observed_procedure(json.dumps(examples), "examples", apply=False)[0] == "open"


@pytest.mark.asyncio
async def test_owner_route_reopens_the_right_format_from_a_new_session(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from interface.routes import chat_observed_procedure, chat_preflight
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())

    async def ask(words, speaker="operator"):
        with scoped_turn(speaker, uuid4().hex):
            response = await chat_observed_procedure.run_chat_procedure(words)
        assert response is not None, words
        body = json.loads(response.body)
        assert body["live_turn_contract"]["model_generation_used"] is False
        return body

    for source in [POSITIONAL, KEYED]:
        result = await ask("Learn and keep a procedure from these observations:\n" + source)
        assert result["status"] == "native_problem_checked", result
        assert ("(_ ◈ 3 ◈ 7)" if source == POSITIONAL else "(kev=_, tir=7, dax=3)") in result["response"]
    for inputs, answer in [("(_ ◈ 6 ◈ -4)", -10), ("(dax=minus two, tir=9, kev=_)", 11)]:
        request = f'Apply procedure for "surplus" to {inputs}'
        response = await ask(request)
        assert response["status"] == "native_problem_checked" and f"computes {answer}" in response["response"]
        assert (await ask(request, speaker="stranger"))["status"] == "native_problem_unresolved"
    for inputs in ["(2 ◈ _ ◈ 9)", "(kev=3, tir=4, dax=_)", "(new=3, tir=4, kev=_)", "feed=9, drift=5"]:
        assert (await ask(f'Apply procedure for "surplus" to {inputs}'))["status"] == "native_problem_unresolved"


@pytest.mark.parametrize("notes, query, operand", [
    (POSITIONAL, "(_ ◈ six ◈ minus four)?", "minus four"),
    (POSITIONAL, "(? ◈ six ◈ -4)", "-4"),
    (KEYED, "How about (dax=6, tir=-4, kev=_)?", "-4"),
    (KEYED, "And (tir=minus four, kev=?, dax=six)", "minus four"),
])
def test_question_in_the_new_notation_reopens_only_a_checked_layout(notes, query, operand):
    text = notes + " " + query
    assert read_observation_prediction(text)
    reply = predict_from_observations({"text": text})
    assert reply[3]["status"] == "proved" and reply[3]["result"] == -10
    reading = reply[3]["reading"]
    drift, feed, hole = reading["value_spans"][-1]
    assert text[slice(*drift)] in {"6", "six"}
    assert text[slice(*feed)] == operand and text[slice(*hole)] in {"?", "_"}
    assert text[slice(*reading["question_span"])] == query
    assert passes_required_replay("prediction from observations", {"text": text}, reply)
    revised = continue_observations(text, "What if feed were nine?", allow_input_revision=True)
    assert predict_from_observations({"text": revised})[3]["result"] == 3
    assert continue_observations(notes + QUESTION, query, allow_input_revision=False) is None
    fresh = continue_observations(notes + QUESTION, query, allow_input_revision=True)
    assert fresh and predict_from_observations({"text": fresh})[3]["result"] == -10


@pytest.mark.parametrize("query", [
    "(_ ◈ _ ◈ -4)?", "(6 ◈ ? ◈ -4)", "(_ | 6 | -4)?", "(? ◈ 6 ◈ -4)?",
    "(7 ◈ 6 ◈ -4)?", "(_ ◈ 6 ◈ -4)? Send it.", "He asked (_ ◈ 6 ◈ -4)?",
    "(_ ◈ 6 ◈ -4) and save it?", "(_ ◈ 6 ◈ about -4)?",
])
def test_compact_followups_refuse_unbound_slots_and_extra_requests(query):
    assert read_observation_prediction(POSITIONAL + " " + query) is None
    assert continue_observations(POSITIONAL + QUESTION, query, allow_input_revision=True) is None


@pytest.mark.asyncio
async def test_owner_route_recovers_the_checked_layout_and_declines_a_different_exchange(monkeypatch):
    from hashlib import sha256
    from unittest.mock import AsyncMock

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_floor_analysis as analysis
    from interface.routes import chat_memory_state, chat_preflight

    session, history = "same-bench", []
    logged = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", logged)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=history))
    for text, value in ((KEYED + QUESTION, -10), ("(tir=4, dax=two, kev=?)", 2),
                        ("What if drift were eleven?", -7)):
        turn = TurnOutcome(origin="user_chat")
        with (bind_turn(turn), bind_turn_evidence_custody(session_id=session, turn_id=turn.turn_id),
              bind_shared_past_scope(SharedPastScope(session, "principal", "owner"))):
            response = await analysis.run_explicit_native_problem(text)
        assert response is not None, text
        body = json.loads(response.body)
        assert body["status"] == "native_problem_checked" and f"yielded {value}." in body["response"]
        assert not body["live_turn_contract"]["model_generation_used"]
        history.append(stamp_runtime_payload({
            **logged.await_args.kwargs["exchange_metadata"], "session_id": session,
            "user": text, "aura": body["response"], "exchange_id": turn.turn_id, "delivery_turn_id": turn.turn_id,
            "delivered_response_sha256": sha256(body["response"].encode()).hexdigest(),
        }))
    again = "(dax=2, kev=_, tir=9)?"
    assert analysis._continued_prediction(history, again, session)
    for field, forged in [("session_id", "elsewhere"), ("aura", "I got 9."), ("answer_incomplete", True),
                          ("user", KEYED.replace("tir", "dev") + QUESTION), ("answer_provenance", {})]:
        wrong = [stamp_runtime_payload({**history[0], field: forged}), *history[1:]]
        assert analysis._continued_prediction(wrong, again, session) is None


UNIT_LOG = (
    "With eight arrivals and three departures, the log shows five changes (pay=5, kex=8, ruv=3). "
    "The log shows -5 changes with 9 departures and 4 arrivals (ruv=9, pay=-5, kex=4). "
    "(ruv=7, kex=10, pay=3). (kex=5, pay=3, ruv=2). "
    "(pay=-2, kex=2, ruv=4). (pay=4, kex=3, ruv=-1)."
)


def test_observed_units_and_predicates_connect_to_a_second_renamed_domain():
    from tests.test_measurement_transfer import ASK, NEW

    target = f" {NEW} {ASK}"
    assert read_observation_prediction(target) is None
    given = read_observation_prediction(UNIT_LOG + target)
    assert given is not None
    result = predict_from_observations(given)
    proof = result[3]
    assert proof["status"] == "proved" and proof["result"] == -3, result[2]
    assert proof["source_reading"]["learned_layout"]["roles"] == {
        "pay": "changes", "kex": "arrivals", "ruv": "departures",
    }
    assert proof["matching_orders"] == [[1, 0]] and len(proof["observation_receipts"]) == 8
    assert proof["reference_end"] == len(UNIT_LOG)
    assert passes_required_replay("prediction from observations", given, result)
    proof["source_reading"]["learned_layout"]["roles"]["pay"] = "arrivals"
    assert not passes_required_replay("prediction from observations", given, result)
    false_target = {"text": UNIT_LOG + target.replace("-4 points", "4 points")}
    assert predict_from_observations(false_target)[3]["status"] == "unresolved"


@pytest.mark.parametrize("replacement", [
    "the clock shows", "the log predicts", "the log never shows", "the log shows about",
])
def test_repeated_units_cannot_hide_a_changed_predicate(replacement):
    with pytest.raises(ValueError):
        read_procedure_examples(UNIT_LOG.replace("The log shows", replacement))


def test_mapping_agrees_with_exhaustive_permutations_for_two_binary_events():
    from itertools import permutations, product

    from core.learning.learned_layout import _correspondence

    roles = ("alpha", "beta", "gamma", "delta")
    slots = ("tap", "dax", "mog", "zin")
    orders = list(permutations(range(4)))
    counts = [0, 0]
    for signatures in product(range(4), repeat=4):
        a, b = zip(*(divmod(s, 2) for s in signatures), strict=True)
        if a[:3] == b[:3]:
            continue
        for order in orders:
            pairs = [(row, tuple(row[i] for i in order)) for row in (a, b)]
            matches = [p for p in orders if all(tuple(long[i] for i in p) == short for long, short in pairs)]
            counts[int(len(matches) == 1)] += 1
            if len(matches) == 1:
                answer = tuple((slots[i], roles[j]) for i, j in enumerate(matches[0]))
                assert _correspondence(roles, slots, pairs) == answer
            else:
                with pytest.raises(ValueError):
                    _correspondence(roles, slots, pairs)
    assert counts == [4800, 576]
