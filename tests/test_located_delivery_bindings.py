"""Typed delivery clarification uses the capability's observed scope."""
from types import SimpleNamespace

import pytest

from core.cognition.invoking_herself import (
    bind_registered_literal_action,
    bind_registered_located_action,
)
from core.language.english_grammar import prewarm_english_grammar
from core.skills.email_adapter import EmailAdapterSkill, EmailInput
from core.skills.sovereign_terminal import SovereignTerminalSkill, TerminalInput


@pytest.fixture(scope="module", autouse=True)
def _load_grammar():
    assert prewarm_english_grammar()


def _registered(form):
    skill = EmailAdapterSkill if form is EmailInput else SovereignTerminalSkill
    return SimpleNamespace(enabled=True, name=skill.name, skill_class=skill,
                           input_model=form, schema_def=form.model_json_schema())


def test_email_missing_inputs_keep_the_address_and_body():
    pending = []
    arguments, operation, _ = bind_registered_literal_action(
        _registered(EmailInput), "Send an email to courier@example.net saying 'The forms are ready.'",
        on_pending=pending.append,
    )
    assert arguments is None and operation == "send"
    gap, = pending
    assert gap.missing == {"subject"}
    assert gap.observed == {"mode": "send", "to": "courier@example.net", "body": "The forms are ready."}

    pending.clear()
    arguments, operation, _ = bind_registered_literal_action(
        _registered(EmailInput), "Email courier@example.net.",
        on_pending=pending.append,
    )
    assert arguments is None and operation == "email"
    gap, = pending
    assert gap.missing == {"subject", "body"}
    assert gap.observed == {"mode": "send", "to": "courier@example.net"}


def test_separate_email_fields_complete_the_send_selector():
    request = (
        "Send an email to courier@example.net. Use 'Collection time' as the subject. "
        "Use 'Wait beside the side entrance.' as the body."
    )
    arguments, operation, gap = bind_registered_literal_action(_registered(EmailInput), request)
    assert not gap and operation == "send"
    assert arguments["mode"] == "send"
    assert arguments["to"] == "courier@example.net"
    assert arguments["subject"] == "Collection time"
    assert arguments["body"] == "Wait beside the side entrance."


def test_a_send_condition_is_preserved_as_unresolved():
    request = (
        "Send an email to courier@example.net after they confirm. Use 'Collection time' as the subject. "
        "Use 'Wait beside the side entrance.' as the body."
    )
    assert bind_registered_literal_action(_registered(EmailInput), request)[0] is None


@pytest.mark.parametrize("said", [
    "Run a command in the terminal.",
    "Could you execute a command in your terminal?",
    "In your terminal, execute a command.",
])
def test_incomplete_terminal_request_asks_for_the_literal_command(said):
    arguments, operation, gap = bind_registered_located_action(_registered(TerminalInput), said)
    assert arguments is None and operation == "execute"
    assert gap.missing == {"command"}
    assert gap.observed == {"action": "execute"}


@pytest.mark.parametrize("said", [
    "Run a command.",
    "Do not run a command in the terminal.",
    "Did you run a command in the terminal?",
    "Run a command in Ruth's terminal.",
    "Run a command in the remote terminal.",
    "Run a command in the terminal tomorrow.",
])
def test_terminal_clarification_requires_an_affirmative_scoped_act(said):
    assert bind_registered_located_action(_registered(TerminalInput), said) == (None, "", None)


def test_open_in_the_addressees_terminal_is_a_file_view():
    arguments, operation, pending = bind_registered_located_action(
        _registered(TerminalInput), "Open '/tmp/receiving-list.txt' in your terminal.",
    )
    assert pending is None and operation == "view_file"
    assert arguments["action"] == "view_file"
    assert arguments["target"] == "/tmp/receiving-list.txt"


def test_the_named_sandbox_owns_the_literal_program():
    from types import SimpleNamespace

    from core.cognition.operation_requests import read_operations
    from core.skills.code_repl import CodeREPLInput, CodeREPLSkill

    def registered(skill, form):
        return SimpleNamespace(name=skill.name, enabled=True, skill_class=skill, input_model=form,
                               schema_def=form.model_json_schema())

    catalog = {
        CodeREPLSkill.name: registered(CodeREPLSkill, CodeREPLInput),
        SovereignTerminalSkill.name: registered(SovereignTerminalSkill, TerminalInput),
    }
    for request, code in (
        ("Run `print(137)` in the Python sandbox.", "print(137)"),
        ("Execute `print(137)` in your Python sandbox.", "print(137)"),
        ("Run print(137) in the Python sandbox.", "print(137)"),
        ("Run print(137) in the Python sandbox and show its stdout.", "print(137)"),
        ("Run `print(137)` in the Python sandbox and show me its stderr.", "print(137)"),
        ('Could you execute print("Chairs in rows") in your Python sandbox?', 'print("Chairs in rows")'),
    ):
        complete = [row for row in read_operations(request, catalog) if row.arguments is not None]
        assert len(complete) == 1
        assert complete[0].name == CodeREPLSkill.name
        assert complete[0].effect_scope == "sandboxed_compute"
        assert complete[0].arguments["code"] == code
    for request in (
        "Do not run `print(137)` in the Python sandbox.",
        "Do not run print(137) in the Python sandbox.",
        "Run print(137) in the Python sandbox tomorrow.",
        "Run print(137) or print(29) in the Python sandbox.",
        "Run print(137) in the sandbox and execute print(29) in the sandbox.",
        "Run print(137) # note) in the Python sandbox.",
        "Run print(137) in another Python sandbox.",
        "Run print(137) in the Python sandbox and show its stdout to him.",
        "Run print(137) in the Python sandbox and show its token.",
        "Run print(137) in the Python sandbox and do not show its stdout.",
        "Run print(137) in the Python sandbox or show its stdout.",
        "Run print(137) in the Python sandbox and show their stdout.",
        "Run `pwd` in the terminal.",
    ):
        assert not any(row.arguments is not None and row.name == CodeREPLSkill.name
                       for row in read_operations(request, catalog))


@pytest.mark.asyncio
async def test_process_output_is_shown_only_after_complete_capture(monkeypatch):
    from core.cognition.operation_requests import OperationReading
    from core.skills.code_repl import CodeREPLSkill
    from interface.routes import chat_capability_inventory
    from interface.routes.chat_bound_operation import execute_bound_operation

    observed = {"ok": True, "returncode": 0, "stdout": "137\n", "stderr": ""}
    async def returned(*args, **kwargs):
        return observed

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", returned)
    reading = OperationReading(CodeREPLSkill.name, None, "execute", "sandboxed_compute", {"code": "print(137)"}, "")
    result = await execute_bound_operation("Run print(137) in the Python sandbox and show its stdout.", reading)
    assert result.complete and result.execution_complete
    assert "stdout" in result.text and "137" in result.text

    del observed["stdout"]
    result = await execute_bound_operation("Show its stdout.", reading)
    assert not result.complete and result.status == "operation_output_unavailable"
