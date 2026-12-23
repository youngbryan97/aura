"""What somebody says of the one they are speaking to, read from how the sentence is built.

"You seem tired" and "I'm tired" hold the same feeling and are news about two
different people. Her reader of a turn tells what is felt and cannot tell by
whom. The sentence can: its subject is "you", and the feeling is what that
subject is said to be.

Read here: a statement whose subject is "you" and whose verb gives that
subject a state ("you seem tired", "you must be exhausted", "I think you're
angry with me"). Not read: what is asked ("are you tired?"), supposed ("if you
are tired"), allowed or advised ("you can be happy with that"), and done ("you
make me happy").

Each is given back as the one spoken to would say it, "I seem tired", because
that is the form a reader of people's own feelings was taught on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["SaidOfYou", "said_of_you", "without_what_is_said_of_you"]

#: Where the parser hangs what a subject is said to be.
_STATE = ("acomp", "oprd", "attr")
#: The helpers that suppose or allow do not state anything. This one does: "you must be tired" is somebody's reading of you.
_CONCLUDES = "must"
#: The tenses a clause that states something carries, and the words that open one that asks.
_TENSED = ("VBZ", "VBP", "VBD")
_ASKING = ("WRB", "WP", "WDT", "WP$")
#: Who is spoken of, turned round: the words of a closed class, with the form of "be" that goes with each.
_TURNED = {"me": "you", "my": "your", "mine": "yours", "myself": "yourself", "your": "my", "yours": "mine", "yourself": "myself"}
_BE = {"are": "am", "'re": "'m", "’re": "’m", "were": "was"}


@dataclass(frozen=True)
class SaidOfYou:
    """One thing said of the one spoken to, and where in the text it was said."""

    said: str
    #: The same clause as the one spoken to would say it.
    as_theirs: str
    start: int
    end: int


def _you(token: Any) -> bool:
    """The one spoken to, as the subject of a clause. "You two" is not her alone."""
    return (token.pos_ == "PRON" and token.morph.get("Person") == ["2"] and token.dep_ in ("nsubj", "nsubjpass")
            and not any(child.pos_ == "NUM" for child in token.children))


def _states(verb: Any, subject: Any) -> bool:
    """Whether this verb says what its subject is like. A participle after "be" does ("you must be exhausted"), and so
    does "be" with a place or a direction ("you're really into this")."""
    if any(child.dep_ in _STATE for child in verb.children) or subject.dep_ == "nsubjpass":
        return True
    return verb.lemma_ == "be" and any(child.dep_ == "prep" for child in verb.children)


def _stated(verb: Any, subject: Any) -> bool:
    """Said to be so: not asked, supposed, allowed or advised, here or in any clause it hangs from."""
    helpers = [child for child in verb.children if child.dep_ in ("aux", "auxpass")]
    if any(helper.tag_ == "MD" and helper.lemma_ != _CONCLUDES for helper in helpers):
        return False
    if not any(word.tag_ in _TENSED or word.tag_ == "MD" for word in (verb, *helpers)):
        return False  # "something to make you feel happy" does not say you do
    if any(child.tag_ in _ASKING and child.i < subject.i for child in verb.children):
        return False  # "no idea why you are sad" takes it as known and says something else
    if verb.i < subject.i or any(helper.i < subject.i for helper in helpers):
        return False
    for clause in (verb, *verb.ancestors):
        if clause.dep_ == "advcl":
            return False
        if clause.dep_ == "ccomp" and any(
            child.pos_ == "SCONJ" and child.i < subject.i and child.lemma_ != "that" for child in clause.children
        ):
            return False
    return True


def _of_its_own(verb: Any) -> list[Any]:
    """The words of this clause, without the clauses joined on to it or the ones it says something about."""
    apart = {child.i for child in verb.children if child.dep_ in ("conj", "cc", "parataxis", "advcl", "punct")}
    return [token for token in verb.subtree
            if token.i not in apart and not any(up.i in apart for up in token.ancestors if up.i != verb.i)]


def _turned_round(words: list[Any]) -> str:
    said: list[str] = []
    before = None
    for word in words:
        if before is not None and word.i != before.i + 1 and not before.whitespace_:
            said.append(" ")  # what was joined on between them has been left out
        before = word
        low = word.lower_
        if _you(word):
            turned = "I"
        elif low == "you":
            turned = "me"
        elif low == "i":
            turned = "you"
        elif low in _BE and any(_you(child) for child in (word.head if word.dep_ in ("aux", "auxpass") else word).children):
            turned = _BE[low]
        elif word.dep_ == "neg" and said and said[-1] == "am":
            turned = " not"  # "aren't" has no such form with "am"
        else:
            turned = _TURNED.get(low, word.text)
        said.append(turned + word.whitespace_)
    text = "".join(said).strip()
    return text[:1].upper() + text[1:]


def said_of_you(text: str) -> tuple[SaidOfYou, ...]:
    """Everything ``text`` states of the one it is said to, in order. Empty where nothing is, or nothing could be read."""
    from core.language.english_grammar import parse

    read = parse(str(text or ""))
    if read is None:
        return ()
    found = []
    for subject in read:
        verb = subject.head
        if not _you(subject) or not _states(verb, subject) or not _stated(verb, subject):
            continue
        words = _of_its_own(verb)
        after = [word for word in words if word.i > max(verb.i, subject.i)] if subject.dep_ == "nsubj" else [
            word for word in words if word.i >= verb.i]
        said = "".join(word.text_with_ws for word in after).strip()
        if said:
            found.append(SaidOfYou(said, _turned_round(words), words[0].idx, words[-1].idx + len(words[-1])))
    return tuple(found)


def without_what_is_said_of_you(text: str) -> str:
    """What is left of ``text`` without what it states of the one spoken to; empty when that was all of it."""
    left, at = [], 0
    for one in said_of_you(text):
        if one.start >= at:
            left.append(text[at:one.start])
            at = one.end
    rest = "".join((*left, text[at:]))
    return rest.strip() if any(letter.isalnum() for letter in rest) else ""
