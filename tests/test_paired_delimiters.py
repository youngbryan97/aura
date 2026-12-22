import json

import pytest

from core.cognition.native_problem import work_out_native_directive
from core.cognition.paired_delimiters import PairedDelimiters, complete_delimiter_prefix


def test_declared_multitoken_pairs_transfer_to_the_same_reader():
    spec = PairedDelimiters(tokens=["BEGIN", "IF", "END-IF", "WHILE"],
                            pairs={"BEGIN": "END", "IF": "END-IF", "WHILE": "END-WHILE"})
    _, answer, _, evidence = complete_delimiter_prefix(spec.model_dump())
    assert answer == "a unique shortest completion"
    assert evidence == {"status": "proved", "checked_tokens": 4, "suffix": ["END-WHILE", "END"]}
    corrected = spec.model_copy(update={"tokens": [*spec.tokens, *evidence["suffix"]]})
    assert complete_delimiter_prefix(corrected.model_dump())[3]["suffix"] == []
    with pytest.raises(ValueError, match="one unique role"):
        PairedDelimiters(tokens=[], pairs={"BEGIN": "END", "IF": "END"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "evidence"), (
    ('Complete the brackets in "{[(".', {"status": "proved", "checked_tokens": 3, "suffix": [")", "]", "}"]}),
    ('Close the delimiters in "([)]".', {"status": "refuted", "position": 3, "token": ")", "expected": "]"}),
))
async def test_the_native_reader_checks_or_refutes_delimiter_completion(utterance, evidence):
    answer = await work_out_native_directive(utterance, within_s=5)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"] == evidence
    assert answer.backend == "paired delimiters"
    assert await work_out_native_directive(f"{utterance} Then read the screen.", within_s=5) is None


@pytest.mark.asyncio
async def test_symbolic_tokens_can_be_supplied_without_an_english_reader():
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "paired delimiters",
                          "inputs": {"tokens": ["</section>"], "pairs": {"<section>": "</section>"}}})
    answer = await work_out_native_directive(request, within_s=5)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"] == {
        "status": "refuted", "position": 1, "token": "</section>", "expected": None,
    }


@pytest.mark.asyncio
async def test_native_audit_reports_the_first_incorrect_checkpoint():
    inputs = {
        "tokens": ["begin", "await", "ready", "end"], "pairs": {"begin": "end", "await": "ready"},
        "checkpoints": [
            {"consumed": 0, "stack": []},
            {"consumed": 2, "stack": ["begin"]},
            {"consumed": 4, "stack": []},
        ],
    }
    request = {"schema": "aura.native_problem.v1", "backend": "paired delimiters", "inputs": inputs}
    answer = await work_out_native_directive(json.dumps(request), within_s=5)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"] == {
        "status": "refuted", "checkpoint": 2, "checked_tokens": 2,
        "reported_stack": ["begin"], "actual_stack": ["begin", "await"],
    }

    inputs["checkpoints"][1]["stack"].append("await")
    _, _, _, evidence = complete_delimiter_prefix(inputs)
    assert evidence == {"status": "proved", "checked_tokens": 4, "suffix": [], "checked_checkpoints": 3}
    inputs["checkpoints"].reverse()
    with pytest.raises(ValueError, match="checkpoints must follow the input order"):
        complete_delimiter_prefix(inputs)


def test_audit_checks_each_copied_segment_against_the_source():
    inputs = {
        "tokens": ["begin", "await", "ready", "end"], "pairs": {"begin": "end", "await": "ready"},
        "checkpoints": [
            {"consumed": 1, "stack": ["begin"], "copied": ["begin"]},
            {"consumed": 3, "stack": ["begin"], "copied": ["ready", "await"]},
            {"consumed": 4, "stack": [], "copied": ["end"]},
        ],
    }
    assert complete_delimiter_prefix(inputs)[3] == {
        "status": "refuted", "checkpoint": 2, "checked_tokens": 3,
        "reported_tokens": ["ready", "await"], "actual_tokens": ["await", "ready"],
    }
    inputs["checkpoints"][1]["copied"].reverse()
    assert complete_delimiter_prefix(inputs)[3]["checked_checkpoints"] == 3


@pytest.mark.asyncio
async def test_native_reader_audits_a_written_delimiter_trace():
    request = (
        "Audit the delimiter trace for `<[]>`:\n"
        "After 0 tokens: stack ``\n"
        "After 2 tokens: copied `<[`, stack `<[`\n"
        "After 4 tokens: copied `>]`, stack ``"
    )
    answer = await work_out_native_directive(request, within_s=8)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"] == {
        "status": "refuted", "checkpoint": 3, "checked_tokens": 4,
        "reported_tokens": [">", "]"], "actual_tokens": ["]", ">"],
    }
    assert await work_out_native_directive(request + "\nThen close the application.", within_s=8) is None


@pytest.mark.asyncio
async def test_compact_request_keeps_its_expanded_proof_in_inquiry_and_task_recovery():
    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.agency.cognitive_loop_pathway import _ObservedInquiry
    from core.cognition.native_problem import INLINE_PROBLEM_CHARS, native_directive_input
    from core.epistemics.checked_answer import answer_from_specialist

    prefix = "[]" * 570 + "("
    request = f"Close the delimiters in `{prefix}`."
    notation = native_directive_input(request)
    assert len(request) < INLINE_PROBLEM_CHARS < len(notation)
    assert native_directive_input(notation) is None
    result = await work_out_native_directive(request, within_s=8)
    assert result is not None and result.complete
    retained = json.loads(json.dumps({"computation_receipt": result.receipt, "summary": result.text}))
    assert AutonomousTaskEngine._checked_computation_receipt(retained, request)
    assert not AutonomousTaskEngine._checked_computation_receipt(retained, notation)
    evidence, status = await _ObservedInquiry()._answer(request)
    assert status == "checked" and evidence is not None and evidence.matches(request)
    assert answer_from_specialist(request.replace("(", "{"), result.receipt) is None
    assert answer_from_specialist(notation, result.receipt) is None
