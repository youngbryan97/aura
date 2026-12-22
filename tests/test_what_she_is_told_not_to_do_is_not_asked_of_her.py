"""What somebody tells her not to do is never read as an act they ask of her (core/language/what_she_is_asked_to_do.py).

1 December 2026, read in the code. A verb joined to one asked for was taken as asked for too, with its own "don't". One
joined to a verb that was denied had no denial beside it, and was taken as an order: "don't open or delete it".
"""
from __future__ import annotations

import pytest

from core.language.english_grammar import parse as _parse
from core.language.english_grammar import prewarm_english_grammar
from core.language.what_she_is_asked_to_do import (
    denied_predicates,
    the_acts_asked_of_her,
    the_parts_that_ask_her,
    the_verbs_asked_of_her,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _grammar():
    if not prewarm_english_grammar():
        pytest.skip("no parser of English here")


@pytest.mark.parametrize(("said", "asked"), [
    ("Don't delete the letter.", []),
    ("Do not open or delete the letter.", []),
    ("Please don't move, rename or delete the letter.", []),
    ("Never delete the letter.", []),
    ("Please don't delete it or anything else.", []),
    ("Don't copy, move or rename it, just read it.", ["read"]),
    ("Don't copy it, move it.", ["move"]),
    ("Don't paint, sand, cut, or burn the fence.", []),
    ("Don't burn the fence and don't cut it.", []),
    ("Don't open it, but read and copy the label.", ["read", "copy"]),
    ("You should paint the fence, but not burn or cut it.", ["paint"]),
    ("Copy the letter, and don't delete it.", ["copy"]),
    ("Open the box but do not empty it.", ["open"]),
    ("Could you paint the fence and not the gate?", ["paint"]),
    ("I don't want you to delete the letter.", []),
    ("I want you to copy the letter.", ["copy"]),
    ("I'll tell you what to depict in a moment.", []),
    ("I'll show you where to look.", []),
    ("I need you to explain how to open Notes.", ["explain"]),
    ("I would like you to show me where to look.", ["show"]),
    ("Try to read the note.", ["try"]),
    ("Start to draw the map.", ["start"]),
    ("Don't copy the letter, but move it.", ["move"]),
    ("Open the box and empty it.", ["open", "empty"]),
])
def test_only_what_is_asked_for_is_asked(said: str, asked: list[str]) -> None:
    assert the_verbs_asked_of_her(said) == asked
    acts = the_acts_asked_of_her(said)
    assert acts is not None and len(acts) == len(asked)
    assert all(verb in act.lower().split() for act, verb in zip(acts, asked, strict=True))


@pytest.mark.parametrize(("said", "denied"), [
    ("Don't open the box, I'm still on a call.", ["open"]),
    ("Do not delete the letter, it is still needed.", ["delete"]),
    ("Please don't play anything, the baby is asleep.", ["play"]),
    ("The sign says do not feed the birds.", []),
    ("If it doesn't open, tell me.", []),
    ("Not sure it works, open it.", []),
])
def test_what_is_forbidden_before_its_reason_is_forbidden(said: str, denied: list[str]) -> None:
    document = _parse(said)
    assert [document[index].text for index in sorted(denied_predicates(document))] == denied


@pytest.mark.parametrize("said", ["Don't open or delete the letter.", "Copy the letter, and don't delete it."])
def test_the_parts_that_ask_her_have_no_denied_act_in_them(said: str) -> None:
    assert not any("delete" in part for part in the_parts_that_ask_her(said) or [])


@pytest.mark.parametrize(("said", "part"), [
    ("Let me look at a position", "Let me look at a position"),
    ("Help me find the PDF I downloaded", "Help me find the PDF I downloaded"),
    ("Make it play faster", "Make it play faster"),
    ("Could you help me write a letter?", "Could you help me write a letter ?"),
])
def test_what_an_act_lets_be_done_is_part_of_it(said: str, part: str) -> None:
    """LIVE 5 December 2026 "Let me look at a position" was read as asking "Let", and nothing on a screen meant that."""
    assert the_parts_that_ask_her(said) == [part]


@pytest.mark.parametrize(("said", "part"), [
    ("Remember when you played 2048", "Remember"),
    ("Tell me that you won", "Tell me"),
])
def test_what_is_said_of_an_act_is_still_not_part_of_it(said: str, part: str) -> None:
    assert the_parts_that_ask_her(said) == [part]


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("grammar", ["PARSER", "LARGE", "UNIVERSAL"])
@pytest.mark.parametrize("way", ["Don't {}.", "Don\u2019t {}.", "Do not {}.", "Never {}.", "Please don\u2019t {}.", "don't {}", "You mustn\u2019t {}."])
def test_every_way_of_saying_not_to_is_a_refusal_to_each_of_her_grammars(way: str, grammar: str) -> None:
    """19 December 2026: "don't delete the file" was no refusal, "don\u2019t email Sam", as a Mac types it, was an order, and "never
    delete it" was one to the parser the binder asks last."""
    from core.language import english_grammar
    from core.language.what_she_is_asked_to_do import denied_predicates, requested_predicates

    name = getattr(english_grammar, grammar)
    if not english_grammar.held(name):
        pytest.skip(f"no {name} here")
    for act in ("delete the file", "email Sam", "look up the Humber Bridge", "open it", "restart"):
        read = english_grammar.parse(way.format(act), name)
        assert denied_predicates(read) and not requested_predicates(read), act


@pytest.mark.parametrize("said", [
    "Don\u2019t wait, Sam\u2019s here; it\u2019s late.", "We\u2019re done.  Aren\u2019t we?", "The dogs\u2019 owner can\u2019t come.",
])
def test_a_not_is_read_whatever_its_apostrophe_and_kept_as_it_was_typed(said: str) -> None:
    from core.language.english_grammar import parse

    typed, straight = parse(said), parse(said.replace("n\u2019t", "n't"))
    assert typed.text == said and [one.text for one in typed.sents] == [said[one.start_char:one.end_char] for one in straight.sents]
    assert [(word.idx, word.dep_, word.head.i, word.tag_, word.lemma_) for word in typed] == [
        (word.idx, word.dep_, word.head.i, word.tag_, word.lemma_) for word in straight]
