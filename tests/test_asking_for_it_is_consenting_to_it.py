"""A confirmation prompt for the thing that was just asked for.

LIVE, 2026-08-21. "build me a small web app… Keep it one self-contained
file" reached build_app, which called it, and the permission model refused:

    [think_and_act] turn=1 tool=build_app
    error:Permission denied: Requires user confirmation

The model already asks whether the person pre-approved this class of action —
`context["user_explicitly_authorized"]` — and nothing in the runtime ever
answered it.

The boundary matters more than the fix. Consent carried by a request covers
the effect that request named, and nothing else.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _handed_off(ceiling: str) -> dict:
    """Capture the authority context passed to native dispatch."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch

    from core.brain.inference_gate import InferenceGate

    given: dict = {}

    async def dispatch(name, text, context, *, arguments):
        given.update(context)
        return {"tool_calls": []}

    namespace = "core.brain.inference_gate_living_context"
    meta = SimpleNamespace(declares_its_arguments=True,
                           schema_def={"type": "object", "additionalProperties": False})
    with (
        patch(f"{namespace}.the_one_asked_for", return_value="build_app"),
        patch(f"{namespace}._call_the_one", dispatch),
        patch("core.container.ServiceContainer.get", return_value=SimpleNamespace(skills={"build_app": meta})),
    ):
        asyncio.run(InferenceGate._tool_grounded_answer_part_1(
            ceiling,
            object(),
            "user",
            ["build_app"],
            "build me a small web app, one self-contained HTML file",
            60.0,
            {"build_app": {}},
        ))
    return given


def test_the_permission_model_is_told_what_was_asked_for() -> None:
    given = _handed_off("read_write_artifacts")
    assert given["user_explicitly_authorized"] is True
    assert given["authorised_effect_scope"] == "read_write_artifacts"


def test_consent_covers_only_the_effect_that_was_named() -> None:
    """Writing a file was asked for. Sending, deleting and spending were not.

    Asserted on what the handoff hands over for each ceiling rather than on
    the spelling of the comparison. This once matched the literal
    `ceiling == "read_write_artifacts"`, which stopped existing the day the
    two ceilings moved into names imported from the one place that decides
    them.
    """
    from core.phases.response_contract import (
        _REQUESTED_ARTIFACT_CEILING,
        _SELF_SERVICE_CEILING,
    )

    for ceiling in (_SELF_SERVICE_CEILING, _REQUESTED_ARTIFACT_CEILING):
        assert _handed_off(ceiling)["user_explicitly_authorized"] is True, ceiling
    # The effects a request does not carry consent for, whatever it asked.
    for ceiling in ("external_io", "privileged_mutation"):
        assert _handed_off(ceiling)["user_explicitly_authorized"] is False, ceiling


def test_an_ordinary_turn_carries_no_consent() -> None:
    from core.phases.response_contract import requested_effect_ceiling

    for ordinary in ("how are you today?", "what is 2 + 2", "read /etc/hosts"):
        ceiling, _scopes = requested_effect_ceiling(ordinary)
        assert ceiling != "read_write_artifacts"


def test_a_build_request_carries_consent_to_write_one_file() -> None:
    from core.phases.response_contract import requested_effect_ceiling

    ceiling, _scopes = requested_effect_ceiling(
        "build me a small web app, one self-contained HTML file"
    )
    assert ceiling == "read_write_artifacts"


def test_the_permission_model_still_asks_when_nobody_authorised() -> None:
    """The gate itself is untouched: without consent it still requires it."""
    model = Path("core/capabilities/permission_model.py").read_text(encoding="utf-8")
    assert 'context.get("user_explicitly_authorized", False)' in model
    assert "Requires user confirmation" in model


@pytest.mark.asyncio
@pytest.mark.parametrize(("skill_name", "request_text", "expected"), [
    ("file_operation", "Read `/tmp/notes.txt` lines 2 through 4",
     {"action": "read", "path": "/tmp/notes.txt", "start_line": 2, "end_line": 4}),
    ("file_operation", "read /tmp/Notes.txt lines 2 through 4",
     {"action": "read", "path": "/tmp/Notes.txt", "start_line": 2, "end_line": 4}),
    ("file_operation", "read /tmp/Notes.txt from line 2 to line 4",
     {"action": "read", "path": "/tmp/Notes.txt", "start_line": 2, "end_line": 4}),
    ("file_operation", "read /tmp/Notes.txt from line 2 to page 4", None),
    ("file_operation", "read /tmp/Notes.txt lines 2 through 4 and /tmp/Other.txt", None),
    ("http_request", "GET https://example.com/report",
     {"method": "GET", "url": "https://example.com/report"}),
    ("http_request", "GET https://example.com/report with a 1500 ms timeout",
     {"method": "GET", "url": "https://example.com/report", "timeout_seconds": 1.5}),
    ("http_request", "GET https://example.com/report without a 10 second timeout", None),
    ("http_request", "GET https://example.com/report with no 10 second timeout", None),
    ("http_request", "GET https://example.com/report with a 10 m timeout", None),
    ("http_request", "GET https://example.com/report with a 10 second timeout only if archived", None),
    ("http_request", "HEAD https://example.com/Report",
     {"method": "HEAD", "url": "https://example.com/Report"}),
    ("http_request", "HEAD https://example.com/Report and stop", None),
    ("http_request", "HEAD to https://example.com/Report", None),
    ("file_operation", "Read /tmp/notes.txt unless the export is private", None),
    ("file_operation", "Read /tmp/notes.txt and /tmp/other.txt", None),
    ("file_operation", "Read /tmp/notes.txt, first paragraph only", None),
    ("file_operation", "Don't read /tmp/notes.txt", None),
    ("file_operation", "Delete /tmp/notes.txt", None),
    ("http_request", "GET https://example.com/report with Authorization: Bearer secret", None),
])
async def test_foreground_dispatch_demands_complete_observed_read_inputs(
    monkeypatch, skill_name, request_text, expected,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.brain import inference_gate_living_context as living
    from core.brain.inference_gate import InferenceGate
    from core.capability_engine import SkillMetadata
    from core.container import ServiceContainer
    from core.skills.file_operation import FileOperationSkill
    from core.skills.http_request import HttpRequestSkill

    skill = {FileOperationSkill.name: FileOperationSkill, HttpRequestSkill.name: HttpRequestSkill}[skill_name]
    meta = SkillMetadata(name=skill.name, description=skill.description, input_model=skill.input_model,
                         skill_class=skill, effect_scope=getattr(skill, "effect_scope", "state_mutation"))
    monkeypatch.setattr(ServiceContainer, "get", lambda *args, **kwargs: SimpleNamespace(skills={skill.name: meta}))
    monkeypatch.setattr(living, "the_one_asked_for", lambda *_args: skill.name)
    dispatch = AsyncMock(return_value={"tool_calls": []})
    monkeypatch.setattr(living, "_call_the_one", dispatch)

    result = await InferenceGate._tool_grounded_answer_part_1(
        "read_only", object(), "user", [skill.name], request_text, 60.0,
        {skill.name: {"parameters": skill.input_model.model_json_schema()}},
    )
    if expected is None:
        dispatch.assert_not_awaited()
        assert result["unbound_capability"]["reason"] == "unresolved_capability_inputs"
        assert "Bearer secret" not in result["unbound_capability"]["detail"]
    else:
        dispatch.assert_awaited_once()
        assert dispatch.await_args.args[:2] == (skill.name, request_text)
        args = dispatch.await_args.kwargs["arguments"]
        assert {name: value for name, value in args.items() if value is not None} == expected
        assert dispatch.await_args.args[2]["authorised_effect_scope"] == "read_only"


@pytest.mark.asyncio
@pytest.mark.parametrize("same_contract", [False, True])
async def test_the_read_contract_can_resolve_a_working_set_but_leaves_equal_matches_open(
    monkeypatch, same_contract,
):
    from unittest.mock import AsyncMock

    from core.brain import inference_gate_living_context as living
    from core.brain.inference_gate import InferenceGate
    from core.capability_engine import CapabilityEngine, SkillMetadata
    from core.container import ServiceContainer
    from core.skills.file_operation import FileOperationSkill
    from core.skills.http_request import HttpRequestSkill

    engine = CapabilityEngine()
    engine.reload_skills()
    if same_contract:
        competing = SkillMetadata(name="also_reads", description="Reads a different store.",
                                   input_model=FileOperationSkill.input_model, skill_class=FileOperationSkill)
    else:
        competing = engine.skills[HttpRequestSkill.name]
    engine.skills[competing.name] = competing
    base = engine.skills[FileOperationSkill.name]
    offered = {meta.name: {"parameters": meta.schema_def} for meta in (base, competing)}
    monkeypatch.setattr(ServiceContainer, "get", lambda *args, **kwargs: engine)
    dispatch = AsyncMock(return_value={"tool_calls": []})
    monkeypatch.setattr(living, "_call_the_one", dispatch)

    response = await InferenceGate._tool_grounded_answer_part_1(
        "read_only", object(), "user", list(offered), "Read /tmp/notes.txt", 60.0, offered,
    )
    if same_contract:
        dispatch.assert_not_awaited()
        assert response["unbound_capability"]["reason"] == "unresolved_capability"
    else:
        dispatch.assert_awaited_once()
        assert dispatch.await_args.args[0] == base.name
        assert dispatch.await_args.kwargs["arguments"]["path"] == "/tmp/notes.txt"


@pytest.mark.asyncio
@pytest.mark.parametrize("registration_changes", [False, True])
async def test_normal_foreground_dispatch_finds_the_read_from_its_own_contract(monkeypatch, registration_changes):
    from unittest.mock import AsyncMock, Mock

    from core.brain import inference_gate_living_context as living
    from core.brain.inference_gate import InferenceGate
    from core.brain.llm import runtime_wiring
    from core.capability_engine import CapabilityEngine
    from core.cognition import invoking_herself
    from core.container import ServiceContainer

    engine = CapabilityEngine()
    engine.reload_skills()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: engine if name == "capability_engine" else default)
    dispatch = AsyncMock(return_value={"tool_calls": []})
    monkeypatch.setattr(living, "_call_the_one", dispatch)
    check = invoking_herself.observe_read_arguments
    http_check = Mock(wraps=check)
    monkeypatch.setattr(
        invoking_herself, "observe_read_arguments",
        lambda meta, text, **options: (http_check if meta.name == "http_request" else check)(meta, text, **options),
    )
    if registration_changes:
        original_map = runtime_wiring.build_agentic_tool_map

        def reload_after_discovery(*args, **kwargs):
            result = original_map(*args, **kwargs)
            engine.reload_skills()
            return result

        monkeypatch.setattr(runtime_wiring, "build_agentic_tool_map", reload_after_discovery)

    def no_legacy_selection(*_args, **_kw):
        pytest.fail("a fully bound native operation needs no inference from a general skill description")

    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", no_legacy_selection)
    result = await InferenceGate.dispatch_foreground_capability(
        None, visible="GET https://example.com/Report", timeout_s=15, origin="user",
    )
    http_check.assert_called_once()
    if registration_changes:
        dispatch.assert_not_awaited()
        assert result.notice and "registration changed" in result.notice
        return
    dispatch.assert_awaited_once()
    assert dispatch.await_args.args[0] == "http_request"
    given = dispatch.await_args.kwargs["arguments"]
    assert given["method"] == "GET" and given["url"] == "https://example.com/Report"
