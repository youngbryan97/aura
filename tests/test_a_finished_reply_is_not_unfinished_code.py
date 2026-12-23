"""Lines that end in commas are found in verse and in lists. LIVE 23 December 2026: a reply of 888 characters that her
model had ended itself was taken for unfinished code by the look of its lines, and the person got no answer."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import assess_model_text_integrity

VERSE = ("for the rain that falls on Tuesday,\nfor the kettle and the bread,\nfor the coat upon the hanger,\n"
         "for the words we left unsaid,")
LIST = "wash the cups;\ndry the plates;\nsweep the floor;\nclose the gate and bring the lantern,"
CUT = "```python\ndef area(w, h):\n    return w *\n```"
WHOLE = "```python\ndef area(w, h):\n    return w * h\n```"
CUT_WITH_NO_FENCE = "def area(w, h):\n    total = w *\n    x = ("


@pytest.mark.parametrize(("reply", "ended", "unfinished"), [
    (VERSE, "eos", False),
    (LIST, "eos", False),
    (VERSE, "length", True),
    (CUT_WITH_NO_FENCE, "length", True),
    (CUT_WITH_NO_FENCE, "", True),
    (CUT, "eos", True),
    (CUT, "length", True),
    (WHOLE, "eos", False),
])
def test_how_it_ended_says_whether_it_is_finished(reply, ended, unfinished) -> None:
    found = assess_model_text_integrity(reply, generation_stop_reason=ended)
    assert ("incomplete_code_response" in found.reasons) is unfinished, found.reasons
