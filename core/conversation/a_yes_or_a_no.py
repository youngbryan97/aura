"""Whether a reply is all that was asked for, a bare yes or no among them.

``closed_answer`` knows a closed request by the words that ask for one: "answer yes or no", "with that word only". Most
yes-or-no questions carry no such words. "Did the ferry leave before noon?" asks for a yes or a no by how it is built, and
"Yes" is the whole of its answer. LIVE 23 December 2026: she thought a question through, answered it in one word, and was
refused twice as too short, and a sentence that was not hers was sent in its place.

The grammar settles it, so this stands apart from ``closed_answer``, which the runtime loads as it starts.
"""

from __future__ import annotations

import re
from typing import Any

from core.conversation.closed_answer import gives_a_closed_answer, is_a_bare_answer
from core.language.what_she_is_asked_to_do import a_yes_or_no_answers

__all__ = ["gives_the_answer_asked_for"]

_OPENS_ON_IT_RE = re.compile(r"\W*(?:yes|no)\b", re.IGNORECASE)


def gives_the_answer_asked_for(message: Any, reply: Any) -> bool:
    """Whether ``reply`` is the closed answer ``message`` asks for, by its words or by how its question is built."""
    if gives_a_closed_answer(message, reply):
        return True
    said = str(reply or "")
    return (is_a_bare_answer(said) and _OPENS_ON_IT_RE.match(said) is not None and not said.rstrip().endswith("?")
            and a_yes_or_no_answers(str(message or "")))
