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
