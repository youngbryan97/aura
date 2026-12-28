"""What stands inside a piece of writing she was asked for, and what she says beside it.

The "I" of a letter is whoever signs it, the evening of a song is the song's, and it may rain in a story. LIVE 21 December
2026 "I am writing to apply for the analyst role" was taken out of a cover letter as work she had not done, and on 23
December lines of a piece she was asked for were taken out as a past she had made up with the person. The checks of what she
says of herself, of the two of them and of this moment read what is hers: a lead-in that ends on a colon, what comes after
the rule under the piece, and a sentence before or after it that speaks of it.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable

__all__ = ["BLOCK", "ThePiece", "outside_the_piece", "said_beside_the_piece", "the_piece_asked_for", "without_a_question_of_her_own_at_the_end"]

#: A line of marks that ends one part of a page.
_RULE = re.compile(r"^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$", re.MULTILINE)
#: The line that opens or closes a block of code.
_FENCE = re.compile(r"^[ \t]*(?:`{3}|~{3})", re.MULTILINE)
BLOCK = re.compile(r"\S(?:.*\S)?(?:\n[ \t]*\S.*)*")


def _points_at_it(sentence: str, before: str, called: frozenset[str]) -> bool:
    """Whether the sentence speaks of the writing from outside: "I will email it to him" with nothing before it that "it"
    could be, or "I am saving the letter". "This letter" is the letter speaking of itself."""
    from core.language.english_grammar import parse

    said, earlier = parse(sentence), parse(before) if before.strip() else ()
    if said is None or earlier is None:
        return True
    named = any(word.pos_ in ("NOUN", "PROPN") for word in earlier)
    for word in said:
        if word.lemma_.lower() in called and word.dep_ != "compound":
            if not any(child.lower_ in ("this", "my") for child in word.children):
                return True
        if word.pos_ == "PRON" and word.lower_ in ("it", "this", "that", "them", "these", "those") and word.dep_ in (
                "dobj", "obj", "pobj", "dative") and not named:
            return True
        named = named or word.pos_ in ("NOUN", "PROPN")
    return False


class ThePiece:
    """A draft that holds a piece of writing she was asked for; ``called`` is what the request calls it."""

    def __init__(self, draft: str, called: frozenset[str]) -> None:
        self._draft, self._called = draft, called
        self._blocks = [match.span() for match in BLOCK.finditer(draft) if not _RULE.fullmatch(match[0])]
        self._ruled = max((match.end() for match in _RULE.finditer(draft)), default=None)

    def is_beside(self, start: int, sentence: str, hers_whole: Callable[[int, int], bool] | None = None) -> bool:
        """Whether the sentence at ``start`` is hers and no part of the piece. ``hers_whole`` says of an opening or a closing
        block that all of it is hers."""
        draft, blocks = self._draft, self._blocks
        at = next((n for n, (low, high) in enumerate(blocks) if low <= start < high), None)
        if at is None:
            return True
        low, high = blocks[at]
        if at == 0 and len(blocks) > 1 and draft[low:high].rstrip("* ").endswith(":"):
            return True
        if at not in (0, len(blocks) - 1):
            return False
        if len(blocks) > 1 and hers_whole is not None and hers_whole(low, high):
            return True
        return (self._ruled is not None and at > 0 and self._ruled <= low) or _points_at_it(sentence, draft[low:start], self._called)


    def without_its_inside(self) -> str:
        """The first and the last block, which may be hers. All that stands between them is the piece."""
        return "\n\n".join(self._draft[low:high] for low, high in dict.fromkeys((*self._blocks[:1], *self._blocks[-1:])))


def the_piece_asked_for(draft: str, request: str) -> ThePiece | None:
    """The draft as a piece of writing asked for in ``request``. None where none was, where it cannot be read, and where the
    piece is a block of code: what is written around that is hers."""
    from core.language.whose_words import what_she_is_to_write

    if _FENCE.search(draft):
        return None
    called = what_she_is_to_write(request) if request.strip() else None
    if called is None and _was_read_as_asking_for_a_text(request):
        called = frozenset()
    return None if called is None else ThePiece(draft, called)


def _was_read_as_asking_for_a_text(request: str) -> bool:
    """Whether this turn was read as asking for a text, in words her grammar does not take for writing ("a dialogue between two
    cats, please"). On 23 and 24 December 2026 lines of six replies were taken out as a past she had made up, and her grammar had
    seen no writing asked for in any of the six. A question put to her is answered by her, so what it is answered with is hers
    whatever else was read."""
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )
    from core.runtime.what_this_turn_asks import licensed

    if not licensed(request, "written"):
        return False
    acts = [act.casefold() for act in the_acts_asked_of_her(request) or ()]
    # "Could you give me an email that says no?" asks for the email. "What did we agree on?" is a question.
    return all(any(act in question.casefold() for act in acts) for question in the_questions_put_to_her(request) or ())


def said_beside_the_piece(draft: str, request: str, sentences: Iterable[str]) -> list[str]:
    """Those of ``sentences`` of the draft that she says herself."""
    said = list(sentences)
    piece = the_piece_asked_for(draft, request) if said else None
    return said if piece is None else [one for one in said if (at := draft.find(one)) < 0 or piece.is_beside(at, one)]


def outside_the_piece(draft: str, request: str) -> str:
    """What of the draft can be hers, for a check on what she says of herself: all of it where no piece of writing was asked for.

    "Let's try it again" in a dialogue somebody wanted was taken for a reply that had broken down, and "the display also shows
    you messages" in the description of a phone for a claim to have read the screen. Both were sent back. A reply that did
    break down is often a single block, so the first and the last block are always looked at, whatever they seem to be.
    """
    piece = the_piece_asked_for(draft, request)
    return draft if piece is None else piece.without_its_inside()


def without_a_question_of_her_own_at_the_end(text: str, request: str) -> str:
    """The reply without the question she ends on out of habit ("What do you think?").

    A question that belongs to what was asked for stays: the last line of a story, the riddle somebody wanted, words the
    request itself holds, an ending it set out. Of 300 replies of 23 and 24 December 2026 the cleanup this is a part of changed five, and one of
    the five came out right.
    """
    from core.runtime.what_this_turn_asks import the_reply_is_the_work

    closing = re.search(r"(?<=[.!?])\s+([A-Z][^.!?]*\?)\s*$", text)
    if closing is None or closing[1].casefold() in request.casefold() or the_reply_is_the_work(request) or not said_beside_the_piece(text, request, [closing[1]]):
        return text
    return text[:closing.start()]
