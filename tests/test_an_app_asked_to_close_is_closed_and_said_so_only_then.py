"""An application she is asked to close is closed, and is said to be closed only when its process has ended.

LIVE 13 December 2026 "Stop playing and close En Croissant." planned one step, opening En Croissant, because every
application a request named was opened whatever was asked of it. The step brought it to the front, and her reply said
it was closed and ended with the lines of a block the runtime had fenced into her context.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.runtime import app_target_resolution as apps

_INSTALLED = (
    apps.InstalledApp("en-croissant", "/mock/en-croissant.app"),
    apps.InstalledApp("Safari", "/mock/Safari.app"),
    apps.InstalledApp("Notes", "/mock/Notes.app"),
    apps.InstalledApp("Calculator", "/mock/Calculator.app"),
)


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(apps, "installed_app_inventory", lambda **_: _INSTALLED)


def _steps(objective: str) -> list[tuple[str, str]]:
    from core.skills.desktop_task import DesktopTaskSkill

    return [(step.action, str(step.target)) for step in DesktopTaskSkill()._derive_steps_from_objective(objective, {})]


def test_an_app_asked_to_close_gets_a_closing_step_and_no_opening_one(installed):
    for said in ("Stop playing and close En Croissant.", "Close En Croissant.", "Please quit Safari"):
        steps = _steps(said)
        assert [action for action, _ in steps] == ["close_app"], (said, steps)
    assert ("open_app", "Notes") in _steps("Open Notes")


def test_words_of_closing_the_binder_does_not_confirm_neither_open_nor_close(installed):
    # "Close Safari's window." still opens Safari: her grammar finds no act in it, as before.
    for said in ("Don't close Safari.", "Do not quit the Calculator app."):
        assert not any(action in {"open_app", "close_app"} for action, _ in _steps(said)), said


def test_the_binder_reads_a_closing_of_one_installed_app(installed):
    from core.skills.sovereign_terminal import SovereignTerminalSkill
    from interface.routes.chat_bound_operation import _read_operations

    form = SovereignTerminalSkill.input_model
    registration = SimpleNamespace(name=SovereignTerminalSkill.name, enabled=True, effect_scope="privileged_mutation",
                                   skill_class=SovereignTerminalSkill, input_model=form,
                                   schema_def=form.model_json_schema())
    catalog = {registration.name: registration}
    for said, expected in (("Quit Safari", "Safari"), ("Close the Calculator app", "Calculator"),
                           ("Could you quit the Calculator application please", "Calculator")):
        (reading,) = _read_operations(said, catalog)
        assert reading.operation == "close_app" and reading.arguments["target"] == expected, said
    for said in ("Do not close Safari", "Did you close Safari?", "Close Safari if it is open"):
        assert not any(item.arguments is not None for item in _read_operations(said, catalog)), said


def test_a_name_spelled_with_a_space_finds_the_bundle_spelled_with_a_hyphen(installed):
    found = apps.exact_installed_app("En Croissant")
    assert found is not None and found.path == "/mock/en-croissant.app"
    assert apps.exact_installed_app("Calculato") is None


def _closing(monkeypatch, *, processes, answer=True):
    from core.capabilities import host_automation

    monkeypatch.setattr(host_automation, "_AN_APP_TAKES_TO_CLOSE_S", 0.5)
    seen = iter(processes)
    last = {"now": ()}

    def table(_app):
        last["now"] = next(seen, last["now"])
        return last["now"]

    asked = []

    async def run(script, **_kwargs):
        asked.append(script)
        return host_automation.AutomationReceipt(action="applescript", target="", adapter="applescript", success=answer)

    monkeypatch.setattr(apps, "processes_of_installed_app", table)
    monkeypatch.setattr(host_automation.AppleScriptRunner, "run", staticmethod(run))
    return host_automation.HostAutomationProvider(), asked


@pytest.mark.asyncio
async def test_closing_is_done_when_its_process_has_ended(installed, monkeypatch):
    host, asked = _closing(monkeypatch, processes=[(4242,), (4242,), ()])
    receipt = await host.close_app("En Croissant")
    assert receipt.success and asked == ['tell application "en-croissant" to quit']


@pytest.mark.asyncio
async def test_an_app_still_running_after_it_was_asked_is_not_said_closed(installed, monkeypatch):
    host, _asked = _closing(monkeypatch, processes=[(4242,)])
    receipt = await host.close_app("Safari")
    assert not receipt.success and "still open" in receipt.error


@pytest.mark.asyncio
async def test_an_app_that_was_not_running_is_not_started_by_being_told_to_quit(installed, monkeypatch):
    host, asked = _closing(monkeypatch, processes=[()])
    receipt = await host.close_app("Safari")
    assert not receipt.success and receipt.error == "Safari was not open." and asked == []


def test_a_closing_step_is_verified_and_said_only_from_its_receipt():
    from core.conversation.effect_claim import render_effect_claims
    from core.skills.desktop_task import DesktopTaskSkill, DesktopTaskStep

    step = DesktopTaskStep(action="close_app", target="Safari", reason="", expect="")
    assert DesktopTaskSkill._verify_step_effect(step, {"ok": True, "closed": "Safari", "effect_verified": True}) == (
        True, "app_not_running=Safari")
    assert DesktopTaskSkill._verify_step_effect(step, {"ok": False, "error": "Safari was asked to close and is "
                                                                             "still open."})[0] is False
    said = render_effect_claims([{"action": "close_app", "ok": True, "effect_verified": True, "index": 0,
                                  "result": {"closed": "Safari", "effect_verified": True}}])
    assert "closed Safari" in said


def test_a_block_fenced_into_her_context_does_not_reach_her_reply():
    from core.conversation.response_reliability import strip_internal_scaffold

    leaked = ("It's closed now.\n\nrequest: Stop playing and close En Croissant.\nobservation: Finder is in front.\n"
              "[END FRESH TURN SENSORY EVIDENCE]")
    assert strip_internal_scaffold(leaked) == "It's closed now."
    assert strip_internal_scaffold("Here.\n[WORK RECORD EVIDENCE]\n{}\n[END WORK RECORD EVIDENCE]\nMore.") == "Here.\n\nMore."
    for kept in ("The marker `[END YOUR OWN SOURCE]` closes an excerpt.", "Time: 4 pm. Place: home."):
        assert strip_internal_scaffold(kept) == kept
