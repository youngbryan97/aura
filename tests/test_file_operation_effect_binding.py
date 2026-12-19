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

pytestmark = pytest.mark.usefixtures("grammars_loaded")

_PATH = "/tmp/aura-file-binding/report.txt"
_DESTINATION = "/tmp/aura-file-binding/archive.txt"


@pytest.mark.asyncio
async def test_file_observations_grade_actual_reads_and_absence(tmp_path):
    skill = FileOperationSkill()
    skill.root_dir = str(tmp_path)
    sample = tmp_path / "segment.txt"
    sample.write_text("outside\nrequested\nend\n", encoding="utf-8")
    read = await skill.execute(FileOpInput(action="read", path=str(sample), start_line=2, end_line=2))
    assert read["verification"] == "observed" and read["content"] == "0002: requested\n"
    listing = await skill.execute(FileOpInput(action="list", path=str(tmp_path)))
    assert listing["verification"] == "observed" and listing["files"] == ["segment.txt"]
    absent = await skill.execute(FileOpInput(action="exists", path=str(tmp_path / "missing")))
    assert absent["verification"] == "observed" and absent["exists"] is False
    failed = await skill.execute(FileOpInput(action="read", path=str(tmp_path / "missing")))
    assert failed["ok"] is False and "verification" not in failed


@pytest.mark.asyncio
async def test_a_decoding_failure_cannot_supply_observed_text(tmp_path):
    skill = FileOperationSkill()
    skill.root_dir = str(tmp_path)
    source = tmp_path / "source.txt"
    source.write_bytes(b"count: 1\xff2\n")

    result = await skill.execute(FileOpInput(action="read", path=str(source)))

    assert result["ok"] is False and "valid UTF-8" in result["error"]
    assert "content" not in result and "verification" not in result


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
    ("delete", {}, ((FileEffect.REMOVED_SOURCE, "boolean", True), (FileEffect.TRANSFERRED_SOURCE, "boolean", False))),
    ("write", {"content": "x"}, ((FileEffect.EDITED, "string", FileEdit.REPLACE.value),)),
    ("append", {"content": "x"}, ((FileEffect.EDITED, "string", FileEdit.APPEND.value),)),
    ("patch", {"content": "x", "start_line": 1, "end_line": 2}, ((FileEffect.EDITED, "string", FileEdit.REPLACE_LINES.value),)),
])
def test_file_contracts_prove_the_typed_effect_with_its_literal_operands(wanted, arguments, requirements):
    observations = {"path": _PATH, **arguments}
    evidence = file_operation_evidence(
        "A request paired with a checked file effect", source="user's typed effect", requested=_required(*requirements),
        observed_arguments=observations,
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


@pytest.mark.parametrize(("said", "admitted"), [
    (f"Open {_PATH} and show me what it says", True),
    (f"Open {_PATH}. What does it say?", True),
    (f"Open {_PATH} or show me what it says", False),
    (f"Open {_PATH} and show her what it says", False),
    (f"Open {_PATH} in TextEdit and show me what it says", False),
    (f"Open {_PATH} and show me why it says that", False),
    (f"Open {_PATH} and show me what {_DESTINATION} says", False),
    (f"Don't open {_PATH}. What does it say?", False),
    (f"Open {_PATH}. What does it say? Send it to my phone.", False),
])
def test_a_content_report_owns_the_opened_resource_and_the_user_as_recipient(said, admitted):
    from core.cognition.what_each_input_is import bind_exact_operation_request

    bound, _ = bind_exact_operation_request(FileOpInput, said, eligible={"read", "exists", "list"})
    if admitted:
        assert bound is not None and bound.given == {"action": "read", "path": _PATH}
        assert bound.came_from["action"].sort == "checked operation effect"
    else:
        assert bound is None


@pytest.mark.parametrize(("said", "action"), [
    (f"Send {_PATH} over to {_DESTINATION}, and don't keep the original", "move"),
    (f"Send {_PATH} to {_DESTINATION} and keep the original", "copy"),
    (f"Send {_PATH} to {_DESTINATION}", None),
    (f"Send {_PATH} to {_DESTINATION} and don't keep a temporary copy", None),
    (f"Send {_PATH} to {_DESTINATION} or don't keep the original", None),
    (f"Send {_PATH} to {_DESTINATION} and don't keep the original after reviewing it", None),
    (f"Don't send {_PATH} to {_DESTINATION} and keep the original", None),
    (f"Send {_PATH} to {_PATH} and don't keep the original", None),
])
def test_a_transfer_and_an_independent_retention_clause_jointly_settle_the_effect(said, action):
    from core.cognition.what_each_input_is import bind_exact_operation_request

    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {}, order=lambda *_: None)
    assert bound.given.get("action") == action
    if action is not None:
        assert bound.ready and bound.given == {"action": action, "path": _PATH, "destination": _DESTINATION}
        verified, _ = bind_exact_operation_request(FileOpInput, said, eligible={"copy", "move"})
        assert verified is not None and verified.given == bound.given
        screened, _ = bind_exact_operation_request(FileOpInput, said, eligible={"read", "exists", "list"})
        assert screened is None


@pytest.mark.parametrize(("said", "action", "arguments"), [
    (f"Rename {_PATH} to {_DESTINATION}", "move", {"destination": _DESTINATION}),
    (f"Could you rename `{_PATH}` to `{_DESTINATION}`?", "move", {"destination": _DESTINATION}),
    (f"Duplicate {_PATH} as {_DESTINATION}", "copy", {"destination": _DESTINATION}),
    (f"Back up {_PATH} into {_DESTINATION}", "copy", {"destination": _DESTINATION}),
    (f"Erase {_PATH}", "delete", {}),
    (f"Overwrite {_PATH} with the words 'all clear'", "write", {"content": "all clear"}),
    (f"Securely erase {_PATH}", None, {}),
    (f"Erase the third line of {_PATH}", None, {}),
    (f"Duplicate and compress {_PATH} as {_DESTINATION}", None, {}),
    (f"Back {_PATH} into {_DESTINATION}", None, {}),
    (f"Overwrite {_PATH} with the words 'all clear' once it is approved", None, {}),
    (f"Could he rename {_PATH} to {_DESTINATION}?", None, {}),
])
def test_a_complete_typed_resource_revision_proves_its_postconditions(said, action, arguments):
    from core.cognition.what_each_input_is import bind_exact_operation_request

    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {}, order=lambda *_: None)
    assert bound.given.get("action") == action
    if action is not None:
        assert bound.ready and bound.given == {"action": action, "path": _PATH, **arguments}
        assert bound.came_from["action"].sort == "checked operation effect"
        complete, _ = bind_exact_operation_request(FileOpInput, said, eligible={action})
        assert complete is not None and complete.given == bound.given


def test_a_file_interval_owns_its_resource_and_print_delivery_stays_open():
    from core.cognition.what_each_input_is import bind_exact_operation_request, display_restatement

    said = f"Print lines 5 through 12 of {_PATH}"
    original = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {}, order=lambda *_: None)
    assert original.given == {"path": _PATH, "start_line": 5, "end_line": 12}
    assert "action" in original.open
    choice = display_restatement(FileOpInput, said, read_operation="read")
    assert choice == f"Read lines 5 through 12 of {_PATH}"
    bound, _ = bind_exact_operation_request(FileOpInput, choice, eligible={"read"})
    assert bound is not None and bound.given == original.given | {"action": "read"}
    assert not display_restatement(FileOpInput, said + " on the office printer", read_operation="read")
    assert not display_restatement(FileOpInput, "Don't " + said.casefold(), read_operation="read")


def test_a_bound_operation_with_unused_nullable_fields_validates_at_the_engine():
    from core.capability_engine import SkillMetadata
    from core.capability_engine_params import _coerce_and_harmonize_params
    from core.cognition.invoking_herself import bind_scoped_operation_arguments

    metadata = SkillMetadata(name=FileOperationSkill.name, description=FileOperationSkill.description,
                             input_model=FileOpInput, skill_class=FileOperationSkill)
    args, gap = bind_scoped_operation_arguments(metadata, f"Duplicate {_PATH} as {_DESTINATION}",
                                               scopes=frozenset({"state_mutation"}))
    assert not gap and args is not None
    assert args["content"] is None
    seen = metadata.validate_arguments(_coerce_and_harmonize_params(args, metadata.input_model))
    assert seen == args


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["move", "copy"])
async def test_exact_transfer_publishes_only_to_an_unoccupied_destination(tmp_path, operation):
    from core.runtime.file_write_gateway import FileWriteGateway

    src, dst = tmp_path / "report", tmp_path / "archive"
    src.write_bytes(b"new content")
    dst.write_bytes(b"keep this")
    gateway = FileWriteGateway()
    transfer = getattr(gateway, f"{operation}_path_async")
    with pytest.raises(FileExistsError):
        await transfer(src, dst, exact_destination=True)
    assert dst.read_bytes() == b"keep this" and src.read_bytes() == b"new content"
    dst.unlink()
    assert await transfer(src, dst, exact_destination=True) == str(dst)
    assert dst.read_bytes() == b"new content" and src.exists() is (operation == "copy")


@pytest.mark.parametrize(("said", "wanted"), [
    (f"Tack 'literal payload' onto the end of {_PATH}", "append"),
    (f"Add 'literal payload' onto the end of {_PATH}", "append"),
    (f"Add the line 'literal payload' to the end of {_PATH}", "append"),
    (f"Add the paragraph 'literal payload' to the end of {_PATH}", None),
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


@pytest.mark.parametrize(("relation", "exists_as_directory", "mode", "inside"), [
    ("to", False, "endpoint", False),
    ("to", True, "endpoint", True),
    ("into", True, "endpoint", True),
    ("into", False, "endpoint", False),
    ("as", False, "exact", False),
])
@pytest.mark.asyncio
async def test_a_bound_transfer_checks_the_destination_relation_against_the_filesystem(
    tmp_path, relation, exists_as_directory, mode, inside,
):
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.governance.action_domain import ActionDomain
    from core.runtime.action_verification import capture_pre_action_state, observe_action_effect
    from core.runtime.file_write_gateway import get_file_write_gateway

    source = tmp_path / "field-notes"
    target = tmp_path / "archive"
    source.write_text("local evidence")
    if exists_as_directory:
        target.mkdir()
    said = f"Copy `{source}` {relation} `{target}`"
    observed, detail = bind_exact_operation_request(FileOpInput, said, eligible={"copy"})
    assert observed is not None, detail
    args = FileOpInput.bound_execution_arguments(said, observed)
    assert args is not None and args.get("destination_mode") == mode

    params = {"op": args["action"], **{field: args[field] for field in ("path", "destination", "destination_mode") if field in args}}
    before = await capture_pre_action_state(ActionDomain.FILE_WRITE, params)
    expected = target / source.name if inside else target
    assert before["exact_destination"] == str(expected)
    copied = await get_file_write_gateway().copy_path_async(source, expected, exact_destination=True)
    observed_effect = await observe_action_effect(
        ActionDomain.FILE_WRITE, params, {"ok": True, "destination": copied}, pre_state=before,
    )
    assert observed_effect["effect_verified"]
    assert source.read_text() == expected.read_text() == "local evidence"


@pytest.mark.asyncio
async def test_a_directory_destination_cannot_turn_into_a_new_filename(tmp_path):
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.governance.action_domain import ActionDomain
    from core.runtime.action_verification import capture_pre_action_state

    missing = tmp_path / "missing"
    source = tmp_path / "field-notes"
    source.write_text("local evidence")
    for said in (f"Copy `{source}` to `{missing}/`", f"Move `{source}` into `{missing}`"):
        observed, detail = bind_exact_operation_request(FileOpInput, said, eligible={"copy", "move"})
        assert observed is not None, detail
        args = FileOpInput.bound_execution_arguments(said, observed)
        assert args is not None and args["destination_mode"] == "directory", args
        params = {"op": args["action"], **{field: args[field] for field in ("path", "destination", "destination_mode")}}
        with pytest.raises(NotADirectoryError):
            await capture_pre_action_state(ActionDomain.FILE_WRITE, params)
        assert source.is_file() and not missing.exists()


@pytest.mark.asyncio
async def test_concurrent_line_appends_preserve_each_extent_and_the_existing_file(tmp_path):
    import asyncio

    from core.governance.action_domain import ActionDomain
    from core.runtime.action_executor import ActionExecutor
    from core.runtime.action_verification import default_action_expectation, observe_action_effect

    domain, action = ActionDomain.FILE_WRITE, "file_operation.append"
    path = tmp_path / "journal.txt"
    path.write_text("earlier note", encoding="utf-8")
    lines = [f"checked entry {number}" for number in range(16)]
    requests = [{"path": str(path), "op": "append_line", "text": line} for line in lines]
    dispatches = await asyncio.gather(*(
        ActionExecutor._dispatch(
            domain=domain, action_name=action, params=params, source="append-regression", will_receipt_id="",
            expectation=default_action_expectation(domain, action), effect_handler=None, execution_timeout_s=2,
        ) for params in requests
    ))
    assert set(path.read_text(encoding="utf-8").splitlines()) == {"earlier note", *lines}
    assert sum(one["append_extent"]["separated"] for one in dispatches) == 1
    assert len({one["append_extent"]["offset"] for one in dispatches}) == len(lines)
    for params, dispatched in zip(requests, dispatches, strict=True):
        assert (await observe_action_effect(domain, params, dispatched))["effect_verified"]
    replaced = tmp_path / "replacement"
    replaced.write_bytes(path.read_bytes())
    replaced.replace(path)
    assert not (await observe_action_effect(domain, requests[0], dispatches[0]))["effect_verified"]


@pytest.mark.asyncio
async def test_an_append_whose_sync_failed_requires_reconciliation(tmp_path, monkeypatch):
    from core.governance.action_domain import ActionDomain
    from core.runtime import atomic_writer
    from core.runtime.action_executor import ActionExecutor
    from core.runtime.action_verification import default_action_expectation

    def broken_sync(*_args, **_kwargs):
        raise OSError("injected I/O error")

    monkeypatch.setattr(atomic_writer, "_fsync_file", broken_sync)
    path = tmp_path / "work.txt"
    domain, action = ActionDomain.FILE_WRITE, "file_operation.append"
    dispatch = await ActionExecutor._dispatch(
        domain=domain, action_name=action, params={"path": str(path), "op": "append_line", "text": "check"},
        source="append-regression", will_receipt_id="", expectation=default_action_expectation(domain, action),
        effect_handler=None, execution_timeout_s=2,
    )
    assert dispatch["ok"] is False and dispatch["manual_reconciliation_required"]
    assert path.read_text() == "check\n"
