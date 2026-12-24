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
from core.language.options_offered import names_an_option
from core.language.the_place_for_the_answer import what_stands_in_its_place
from core.language.what_she_is_asked_to_do import a_yes_or_no_answers

__all__ = ["gives_the_answer_asked_for"]

_OPENS_ON_IT_RE = re.compile(r"\W*(?:yes|no)\b", re.IGNORECASE)


def gives_the_answer_asked_for(message: Any, reply: Any) -> bool:
    """Whether ``reply`` is the closed answer ``message`` asks for, by its words or by how its question is built, or gives it in
    the place the message names for its answer.

    24 December 2026, over 135 practice puzzles that say how to give the answer: "The answer is: (D)" to a question about a
    date was refused for holding no number, and "The answer is: Yes" sent back as leaving parts of the puzzle unanswered.
    """
    if gives_a_closed_answer(message, reply):
        return True
    asked, said = str(message or ""), str(reply or "")
    given = what_stands_in_its_place(asked, said)
    if given and names_an_option(asked, given):
        return True
    answer = given or (said if is_a_bare_answer(said) and not said.rstrip().endswith("?") else "")
    return _OPENS_ON_IT_RE.match(answer) is not None and a_yes_or_no_answers(asked)
