r"""The \t of a \text is no stray tab. Before MATH-500, 23 December 2026: 384 of 7,500 published solutions were held to be damaged,
and 16 of 1,500 lost the line that had the answer in its box, read as work still to come."""
from __future__ import annotations

import pytest

from core.conversation.escaped_controls import (
    has_escaped_whitespace_artifact,
    repair_escaped_whitespace_artifacts,
)
from core.conversation.unbacked_work_claims import unbacked_work_claims

BLOCK = "Adding them up:\n\\begin{align*}\na &= \\text{two and } b \\\\\nb &\\neq 3\n\\end{align*}\nSo the way is \\boxed{\\text{east}}."


def test_a_named_block_and_a_command_are_left_alone() -> None:
    assert not has_escaped_whitespace_artifact(BLOCK)
    assert repair_escaped_whitespace_artifacts(BLOCK) is None


@pytest.mark.parametrize("damaged", [
    "First line.\\nSecond line.", BLOCK + "\\nAnd that is all.", "He said {so}.\\nThen he left.", 'Done.\\n{"a": 1}',
])
def test_a_stray_escape_is_still_found(damaged) -> None:
    assert has_escaped_whitespace_artifact(damaged)
    assert "\\n" not in (repair_escaped_whitespace_artifacts(damaged) or "\\n").replace("\\neq", "")


def test_the_line_with_the_boxed_answer_stands() -> None:
    said = "Substituting $q=47$ into $t + q = 59$ gives $t = \\boxed{12}$."
    assert not unbacked_work_claims(said)
    assert unbacked_work_claims("Deploying the update to the server now.")
