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
