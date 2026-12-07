"""File requests bind their operation when an independent effect settles it."""

import pytest

from core.cognition.procedure import Precondition
from core.cognition.semantic_argument_options import RequestedEffects
from core.cognition.what_each_input_is import held_in, what_each_input_is
from core.runtime.argument_types import operation_argument_contracts
from core.skills.file_operation import FileOperationSkill, FileOpInput
from core.skills.file_operation_effects import (
    FILE_OPERATION_CONTRACTS,
    FileEdit,
    FileEffect,
    FileResult,
    file_operation_evidence,
)

_PATH = "/tmp/aura-file-binding/report.txt"
_DESTINATION = "/tmp/aura-file-binding/archive.txt"


def _required(*conditions):
    return RequestedEffects(required=tuple(Precondition(key, kind, value) for key, kind, value in conditions))


@pytest.mark.parametrize(("wanted", "arguments", "requirements"), [
    ("move", {"destination": _DESTINATION}, ((FileEffect.TRANSFERRED_SOURCE, "boolean", True),
                                             (FileEffect.SOURCE_PRESENT, "boolean", False))),
    ("copy", {"destination": _DESTINATION}, ((FileEffect.TRANSFERRED_SOURCE, "boolean", True),
                                             (FileEffect.SOURCE_PRESERVED, "boolean", True))),
    ("read", {}, ((FileEffect.RETURNED, "string", FileResult.TEXT.value),)),
    ("read", {"start_line": 5, "end_line": 12}, ((FileEffect.RETURNED, "string", FileResult.TEXT.value),)),
    ("list", {}, ((FileEffect.RETURNED, "string", FileResult.ENTRIES.value),)),
    ("exists", {}, ((FileEffect.RETURNED, "string", FileResult.PRESENCE.value),)),
    ("delete", {}, ((FileEffect.SOURCE_PRESENT, "boolean", False), (FileEffect.TRANSFERRED_SOURCE, "boolean", False))),
    ("write", {"content": "x"}, ((FileEffect.EDITED, "string", FileEdit.REPLACE.value),)),
    ("append", {"content": "x"}, ((FileEffect.EDITED, "string", FileEdit.APPEND.value),)),
    ("patch", {"content": "x", "start_line": 1, "end_line": 2}, ((FileEffect.EDITED, "string", FileEdit.REPLACE_LINES.value),)),
])
def test_file_contracts_prove_the_typed_effect_with_its_literal_operands(wanted, arguments, requirements):
    observations = {"path": _PATH, **arguments}
    evidence = file_operation_evidence(
        "A request paired with a checked file effect", source="user's typed effect", requested=_required(*requirements),
        observed_arguments=observations, source_present=True if wanted == "delete" else None,
    )
    contracts = operation_argument_contracts(FileOpInput, "action")
    eligible = [action for action, contract in contracts.items() if contract.accepts_supplied(observations)]
    assert evidence.unique_option(eligible, bound_arguments=observations) == wanted
    assert evidence.unique_option(eligible, bound_arguments=arguments) is None
    assert evidence.unique_option(eligible, bound_arguments=observations | {"path": _DESTINATION}) is None


def test_a_transfer_request_stays_open_until_the_originals_disposition_is_settled():
    said = f"Transfer {_PATH} to {_DESTINATION}"
    arguments = {"path": _PATH, "destination": _DESTINATION}
    transfer = (FileEffect.TRANSFERRED_SOURCE, "boolean", True)

    def with_effects(*conditions):
        evidence = file_operation_evidence(
            said, source="user's typed effect", requested=_required(transfer, *conditions), observed_arguments=arguments,
        )
        return what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {}, operation_effects=evidence)

    undecided = with_effects()
    assert undecided.given == arguments and "action" in undecided.open
    copied = with_effects((FileEffect.SOURCE_PRESERVED, "boolean", True))
    moved = with_effects((FileEffect.SOURCE_PRESENT, "boolean", False))
    assert copied.ready and copied.given == arguments | {"action": "copy"}
    assert moved.ready and moved.given == arguments | {"action": "move"}
    assert moved.came_from["action"].source == "user's typed effect"


def test_required_text_from_the_effect_source_cannot_be_dropped_from_a_write():
    said = f"Change {_PATH}"
    evidence = file_operation_evidence(
        said,
        source="user's typed effect",
        requested=_required((FileEffect.EDITED, "string", FileEdit.REPLACE.value)),
        observed_arguments={"path": _PATH, "content": "dont lose this"},
    )
    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {}, operation_effects=evidence)
    assert not bound.ready and "action" not in bound.given


def test_presence_query_does_not_forecast_presence_and_contract_coverage_matches_dispatch():
    contracts = FILE_OPERATION_CONTRACTS
    assert contracts.keys() == operation_argument_contracts(FileOpInput, "action").keys()
    assert contracts.keys() == FileOperationSkill.ACTION_EFFECT_SCOPES.keys()
    query = contracts["exists"].forecast()
    request = _required((FileEffect.SOURCE_PRESENT, "boolean", True))
    assert query.assess(request, {}).unobserved == {FileEffect.SOURCE_PRESENT}
    assert query.assess(request, {FileEffect.SOURCE_PRESENT: False}).refuted


@pytest.mark.parametrize(("said", "admitted"), [
    (f"Check if {_PATH} is there", True),
    (f"Is {_PATH} there?", True),
    (f"Is there a {_PATH}?", True),
    (f"Was {_PATH} there?", False),
    (f"Check if {_PATH} is there today", False),
    (f"Check if {_PATH} is there before sending it", False),
    (f"Don't check if {_PATH} is there", False),
    (f"If {_PATH} is there, show it to me", False),
    (f"Check if {_PATH} is there and move it", False),
])
def test_polar_presence_questions_bind_only_the_complete_read(said, admitted):
    from core.cognition.what_each_input_is import bind_exact_operation_request

    bound, _ = bind_exact_operation_request(FileOpInput, said, eligible={"read", "exists", "list"})
    if admitted:
        assert bound is not None and bound.given == {"action": "exists", "path": _PATH}
    else:
        assert bound is None


@pytest.mark.parametrize(("said", "wanted"), [
    (f"Tack 'literal payload' onto the end of {_PATH}", "append"),
    (f"Add 'literal payload' onto the end of {_PATH}", "append"),
    (f"Tack 'literal payload' onto the front of {_PATH}", None),
    (f"Tack 'literal payload' onto the end of {_PATH} after review", None),
    (f"Describe what it means to tack 'literal payload' onto the end of {_PATH}", None),
    (f"Don't tack 'literal payload' onto the end of {_PATH}", None),
    (f"Replace {_PATH} with 'literal payload'", None),
])
def test_position_and_payload_prove_an_append_without_choosing_from_the_verb(said, wanted):
    from core.cognition.what_each_input_is import bind_exact_operation_request

    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {})
    assert bound.given.get("action") == wanted
    if wanted is not None:
        assert bound.ready and bound.given == {"action": "append", "path": _PATH, "content": "literal payload"}
        screened, _ = bind_exact_operation_request(FileOpInput, said, eligible={"read", "exists", "list"})
        assert screened is None
