"""Tool arguments containing programs need room for the complete program."""

def test_a_call_carrying_code_is_allowed_a_document() -> None:
    """The other half of the same budget, already there and worth holding.

    A tool whose argument is a program needs room for a program. This asserts
    the rule rather than the number, because the number is the runtime's own.
    """

    from core.brain.llm.mlx_client import _tool_call_budget, _tools_can_carry_a_document

    carries = {
        "code_repl": {"parameters": {"properties": {"code": {"type": "string"}}}}
    }
    plain = {
        "file_operation": {"parameters": {"properties": {"path": {"type": "string"}}}}
    }
    assert _tools_can_carry_a_document(carries)
    assert not _tools_can_carry_a_document(plain)
    assert _tool_call_budget(399, 4096, carries) == 4096
    assert _tool_call_budget(399, 4096, plain) == 399
