"""What a sentence says was done, by whom and to what, however it is put.

"Picasso painted Guernica", "Guernica was painted by Picasso", "Guernica, painted by Picasso in 1937" and "Picasso, who painted
Guernica" say one thing. Her grammar gives each word its part, and the parts stay put when the order of the words changes: who
acts, what they do, and what it is done to. "Guernica painted Picasso" has the same words and other parts, so it says another.
A noun says it too: "a painting by Picasso", "the author of Dracula", "Fleming's discovery of penicillin". Which doing a noun comes
of is WordNet's to say (core/language/what_a_word_names.py).

A sentence is taken at its word only where it says the thing itself. What somebody is said to have done, what may have been or
was not done, what is asked, and what stands inside quotation marks are none of them said by the sentence.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

__all__ = ["Doing", "doings_in", "said_by_itself", "the_doing"]

#: Arcs from a word up to what it belongs to that leave what it says still said by the sentence. Anything else on the way up (what
#: is reported, supposed, wished or tried) is said by somebody, or not at all.
_STILL_SAID = frozenset({"ROOT", "conj", "relcl", "acl", "appos", "nsubj", "nsubjpass", "dobj", "pobj", "prep", "attr", "agent", "dative",
                         "npadvmod", "compound", "nmod", "poss", "advcl"})
#: What may hang from a doing and leave it as it was said: its own parts, where and when, and the marks round it.
_ITS_OWN = frozenset({"nsubj", "nsubjpass", "dobj", "agent", "aux", "auxpass", "prep", "npadvmod", "punct", "conj", "cc", "advcl", "prt",
                      "relcl", "dative", "dep", "appos"})


@dataclass(frozen=True, slots=True)
class Doing:
    """One thing done: the word for it, who did it, what it was done to, and what else is said of how."""

    act: Any
    by: Any
    to: Any
    how: frozenset[str]
    #: How a noun has to go with a doing to say it here; "" for a verb.
    as_said: str = ""

    def words_for_who(self) -> list[Any]:
        """The word for who did it, and any that names them again beside it: "the painter Pablo Picasso", "Picasso, a Spaniard"."""
        return [self.by, *(one for one in self.by.children if one.dep_ == "appos")]

    def words_for_what(self) -> list[Any]:
        """The same for what it was done to: "the novel Dracula" was written, and so was Dracula."""
        return [self.to, _who(self.to), *(one for one in self.to.children if one.dep_ == "appos")]

    def is_doing(self, verb: str) -> bool:
        """Whether this is the doing ``verb`` (its lemma, with its particle where it has one) names."""
        if self.act.pos_ in ("VERB", "AUX"):
            return " ".join([self.act.lemma_.casefold(), *(w.lower_ for w in self.act.children if w.dep_ == "prt")]) == verb
        from core.language.what_a_word_names import comes_of_doing

        return self.as_said in comes_of_doing(self.act.lemma_, verb)


def _child(word: Any, *deps: str) -> Any | None:
    found = [one for one in word.children if one.dep_ in deps]
    return found[0] if len(found) == 1 else None


def _stands_for(word: Any, act: Any) -> Any:
    """What a relative pronoun stands for: the word its clause hangs from."""
    return act.head if act.dep_ == "relcl" and word.tag_ in ("WP", "WDT") else word


def _who(word: Any) -> Any:
    """Whom a word for somebody is about: "the physicist who found it" is, in "Heisenberg was the physicist who found it" and in
    "Heisenberg, the physicist who found it", Heisenberg. A name is whom it names: "his son was Sax, who invented it"."""
    while word.pos_ != "PROPN":
        if word.dep_ == "appos":
            word = word.head
        elif word.dep_ == "attr" and word.head.lemma_ == "be" and (subject := _child(word.head, "nsubj")) is not None:
            word = subject
        else:
            break
    return word


def _of(word: Any, preposition: str) -> Any | None:
    """What ``word`` is said to be "by" or "of"."""
    for one in word.children:
        if one.dep_ in ("prep", "agent") and one.lower_ == preposition:
            return _child(one, "pobj")
    return None


def _named_by(noun: Any) -> Iterator[Any]:
    """What a noun is said of: "a painting" of Guernica in "Guernica is a painting", "Guernica, a painting" and "the painting
    Guernica"."""
    if (whole := _who(noun)) != noun:
        yield whole
    for one in noun.children:
        if one.dep_ == "appos":
            yield one
    if noun.dep_ in ("compound", "nmod") and noun.head.pos_ == "PROPN":
        yield noun.head


def _said_with_a_noun(noun: Any) -> Iterator[Doing]:
    of, by = _of(noun, "of"), _of(noun, "by")
    if by is None and noun.dep_ in ("compound", "nmod"):
        by = _of(noun.head, "by")
    whose = _child(noun, "poss") or (_child(noun.head, "poss") if noun.dep_ in ("compound", "nmod") else None)
    for maker in (by, whose):  # "a painting by Hopper", "Hopper's painting"
        for thing in _named_by(noun) if maker is not None else ():
            yield Doing(noun, _who(maker), thing, frozenset(), "what")
    if of is not None:
        if whose is not None:
            yield Doing(noun, _who(whose), of, frozenset(), "itself")
        elif by is not None:
            yield Doing(noun, _who(by), of, frozenset(), "itself")
        for somebody in _named_by(noun):
            yield Doing(noun, somebody, of, frozenset(), "who")


def doings_in(read: Any) -> Iterator[Doing]:
    """Each thing the parsed sentence or sentences give as done by somebody to something."""
    for act in read:
        if act.pos_ in ("NOUN", "PROPN"):
            yield from _said_with_a_noun(act)
        if act.pos_ != "VERB":
            continue
        by_whom = _child(act, "agent")
        if by_whom is not None or (act.dep_ == "acl" and act.tag_ == "VBN"):
            by = _child(by_whom, "pobj") if by_whom is not None else None
            to = act.head if act.dep_ == "acl" else _child(act, "nsubjpass")
            if to is None and act.dep_ == "relcl":
                to = act.head
            # "Designed by Gehry, the museum opened in 1997."
            if to is None and act.dep_ == "advcl" and act.tag_ == "VBN" and act.i < act.head.i:
                to = _child(act.head, "nsubj", "nsubjpass")
        else:
            by, to = _child(act, "nsubj"), _child(act, "dobj")
            if to is None and act.dep_ == "relcl" and by is not None and by.tag_ not in ("WP", "WDT"):
                to = act.head
        # "He wrote it and directed it": who did the second is who did the first.
        if by is None and by_whom is None and act.dep_ == "conj" and act.head.pos_ == "VERB" and to is not None:
            by = _child(act.head, "nsubj")
        if by is None or to is None:
            continue
        how = frozenset(word.lower_ for word in act.children if word.dep_ not in _ITS_OWN)
        yield Doing(act, _who(_stands_for(by, act)), _stands_for(to, act), how)


def said_by_itself(doing: Doing) -> bool:
    """Whether the sentence says it was done, in its own voice."""
    act = doing.act
    # What is said in passing ("to Bell, who invented it", "the novel by Plath was") stands whatever is said of it, and is whole
    # though the sentence is cut short after it.
    in_passing = act.dep_ in ("relcl", "acl") or (act.pos_ in ("NOUN", "PROPN") and act.dep_ != "attr")
    if not in_passing and act.sent.text.rstrip().endswith(("?", "…", "...")):
        return False
    own = act.subtree if in_passing else act.sent
    if any(word.tag_ == "MD" or (word.dep_ == "neg" and not _is_another(word, doing)) for word in own):
        return False
    up = doing.act
    while True:
        if up.dep_ not in _STILL_SAID or any(word.dep_ == "mark" for word in up.children):
            return False
        # "According to one story, he did": what stands before it is whose word it is.
        if up.pos_ in ("VERB", "AUX") and any(word.dep_ == "prep" and word.tag_ == "VBG" for word in up.children):
            return False
        if up.head == up:
            break
        up = up.head
    return not _is_quoted(doing)


def _is_another(no: Any, doing: Doing) -> bool:
    """Whether a "not" only says who or what it was not: "built by Trevithick, not Stephenson"."""
    return no.head.pos_ in ("NOUN", "PROPN") and no.i > max(doing.act.i, doing.by.i, doing.to.i) and no.head not in (doing.by, doing.to)


def _is_quoted(doing: Doing) -> bool:
    from core.language.typography import quotation_spans

    text = doing.act.doc.text
    return any(low <= doing.act.idx < high for low, high in quotation_spans(text, include_unclosed=True))


def the_doing(said: str) -> Doing | None:
    """The one thing a plain statement says was done, or None."""
    from core.language.english_grammar import parse

    read = parse(re.sub(r"\s+", " ", str(said or "")).strip())
    found = [one for one in doings_in(read) if one.act.dep_ == "ROOT"] if read is not None else []
    return found[0] if len(found) == 1 else None
