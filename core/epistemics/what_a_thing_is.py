"""What a thing is, as independent sources say it, read from the grammar of their sentences and never by her model.

An inquiry of hers about a thing names it and asks nothing more: "Subtraction", "Sync (Unix)", "Chess engine". Until
24 November 2026 her model turned such a name into questions and judged what the pages answered. Since then the name
itself has been the question, and her checker reads only a statement found word for word in two sources, so it
credited none of them: on 8 December her record held 24 inquiries and not one question answered.

A person who looks a thing up reads first what it is. A page says so in a sentence in the present tense whose subject
is the thing and whose verb is "be" with a noun after it: "Subtraction is an operation that represents removal of
objects from a collection." The noun is the class the page puts the thing in, its genus in Aristotle's sense of a
definition. Where the noun only counts ("Blue is one of the three primary colours"), the class is what it is one of.
Two sources agree on what a thing is when they put it in the same class: the same word as spaCy's English vocabulary
spells it, so "colour" and "color" are one word, or one that WordNet says is a kind of the other, so a page that calls
an octopus a mollusk bears out one that calls it an animal, and the more particular of two classes both bear out is the
answer. Where no two say what it is, they may say one thing it does or that is done with it. Whether they are two sources at all is her rule for every fact she
verifies (what_she_has_verified._assess): two publishers, different material, one of them of reference standing.

A name with a qualifier in brackets is that sense of the name. A page that never uses the qualifier's words is about
another sense and is not read for it: sync.com is not "Sync (Unix)".

What it does on pages of her own search: ``MEASURED`` below.
"""
from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from unicodedata import normalize

if TYPE_CHECKING:
    from core.epistemics.checked_answer import AnswerEvidence
    from core.epistemics.what_she_has_verified import SourceReading

__all__ = ["MEASURED", "Said", "definitions_in", "said_of_it", "thing_named", "what_they_say_of_it"]

#: Measured 20 December 2026 on 54 everyday things looked up through her own search, each with its results' pages read:
#: how many two counted sources answered. 24 topics it was built on, then 30 written down before and scored once.
#:   the same class word, the first four results in the search's order (what she had): 2 of 24 built on; 7 of 30 held back
#:   this reader, her six best results by standing, Bing's links opened and a host that asks her to wait asked again:
#:   15 of 24; 15 of 30
#: The pages could have settled 19 and 27. All 30 answers were true. In one the second quotation does not bear the first
#: out, though WordNet says it may ("Falconry is also an icon of Arabian culture" for "an art": an icon can be a picture).
MEASURED = "built on 15/24, held back 15/30, 0 wrong, 1 on a poor quotation; before: 2/24, 7/30"

#: The most of a page read, as her checker reads it.
_READ = 9_000
#: A qualifier in brackets after a name: "Sync (Unix)".
_QUALIFIED = re.compile(r"(.+?)\s*\(([^()]+)\)")


def _keys(token: Any) -> frozenset[str]:
    """The ways a word may be matched: its lemma, and the lemma and the word as the vocabulary spells them."""
    lemma = token.lemma_.lower()
    return frozenset({lemma, token.vocab[lemma].norm_, token.norm_})


def _content(tokens: Any) -> list[Any]:
    return [t for t in tokens if t.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"} and not t.is_punct]


def thing_named(question: str) -> tuple[Any, list[Any], list[Any]] | None:
    """The thing a bare name asks about: its head word, its words and the qualifier's words, each parsed; None for
    anything that says or asks something (a finite verb, a question mark)."""
    from core.language.english_grammar import parse

    words = " ".join(normalize("NFC", str(question or "")).split())
    if not words or len(words) > 120 or any(char in words for char in '?!"“”'):
        return None
    qualifier = ""
    if (bracketed := _QUALIFIED.fullmatch(words)) is not None:
        words, qualifier = bracketed.group(1), bracketed.group(2)
    named = parse(words)
    if named is None or len(list(named.sents)) != 1:
        return None
    if any("Fin" in token.morph.get("VerbForm") for token in named):
        return None
    head = next(iter(named.sents)).root
    words_of = _content(named)
    qualified = parse(qualifier) if qualifier else None
    return head, words_of or [head], _content(qualified) if qualified is not None else []


#: What a noun's own words are: those that narrow it before it ("sky blue", "a software engine"), and a number or a noun
#: joined to it on either side ("Multiplication 4 in a Row"). What follows it in an apposition, a clause or a phrase says
#: more of the same thing, as in "Spanish (español), also known as Castilian".
_OWN = {"compound", "amod", "nmod", "poss", "nummod", "det", "case", "punct"}
_EITHER_SIDE = {"compound", "nummod"}


def _own_words(noun: Any) -> list[Any]:
    out = [noun]
    for child in noun.children:
        if (child.i < noun.i and child.dep_ in _OWN) or child.dep_ in _EITHER_SIDE:
            out.extend(_own_words(child))
    return out


def _is_the_thing(subject: Any, head: Any, words: Sequence[Any], qualifier: Sequence[Any]) -> bool:
    """Whether a sentence's subject is the thing: its head word is the thing's, every word of the name is among its own
    words, and it has no word of its own the name and its qualifier do not have. "Sky blue" is not blue."""
    if not _keys(subject) & _keys(head):
        return False
    own = [_keys(t) for t in _content(_own_words(subject))]
    named = [_keys(word) for word in (*words, *qualifier)]
    return (all(any(_keys(word) & one for one in own) for word in words)
            and all(any(one & name for name in named) for one in own))


def _class_of(predicate: Any) -> Any | None:
    """The class a noun after "be" puts the subject in: the noun itself, or what a number or pronoun counts."""
    if predicate.pos_ in {"NOUN", "PROPN"}:
        return predicate
    if predicate.pos_ in {"NUM", "PRON", "DET"}:
        for prep in (c for c in predicate.children if c.dep_ == "prep"):
            for object_ in (c for c in prep.children if c.dep_ == "pobj" and c.pos_ in {"NOUN", "PROPN"}):
                return object_
    return None


@dataclass(frozen=True)
class Said:
    """One thing a sentence says of its subject: that it is a ``noun``, that it does something to one, or that it is
    used for one. ``link`` is the preposition the noun hangs from, where it hangs from one."""

    verb: str
    noun: str
    link: str = ""

    def bears_out(self, other: Said) -> bool:
        """Whether a page that says this says that too: the same of the same noun, or of one that is a kind of it."""
        from core.language.what_a_word_names import names_a_kind_of

        return (self.verb, self.link) == (other.verb, other.link) and (
            self.noun == other.noun or names_a_kind_of(self.noun, other.noun))


def _word(noun: Any) -> str:
    return str(noun.vocab[noun.lemma_.lower()].norm_)


def _said_by(root: Any, head: Any) -> list[Said]:
    if root.lemma_ == "be":
        for predicate in (c for c in root.children if c.dep_ == "attr"):
            class_ = _class_of(predicate)
            if class_ is not None and not _keys(class_) & _keys(head):
                return [Said("be", _word(class_))]
        return []
    if root.pos_ != "VERB":
        return []
    passive = any(c.dep_ == "auxpass" for c in root.children)
    verb = f"be {root.text.lower()}" if passive else root.lemma_.lower()
    found = [Said(verb, _word(c)) for c in root.children if c.dep_ == "dobj" and c.pos_ in {"NOUN", "PROPN"}]
    for link in (c for c in root.children if c.dep_ == "prep"):
        found += [Said(verb, _word(c), link.lemma_.lower()) for c in link.children
                  if c.dep_ == "pobj" and c.pos_ in {"NOUN", "PROPN"}]
    return found


def said_of_it(text: str, head: Any, words: Sequence[Any], qualifier: Sequence[Any] = ()) -> list[tuple[Said, str]]:
    """What each sentence of a page whose subject is the thing says of it, in the present and as so, with the sentence,
    in the page's order."""
    from core.epistemics.checked_answer import published_assertions

    # A page is read a line at a time, as her page reader keeps it: a title or a table's cell has no full stop, and
    # read on into the next line it became the subject of the first sentence ("Medical condition Pain Pain is ...").
    found = []
    for sentence, published in published_assertions(text, past_asides=True):
        root = sentence.root
        tensed = next((c for c in root.children if c.dep_ in {"aux", "auxpass"} and "Fin" in c.morph.get("VerbForm")), root)
        if sentence.text.rstrip().endswith("?") or "Pres" not in tensed.morph.get("Tense"):
            continue
        if any(c.dep_ in {"neg", "mark"} or c.tag_ == "MD" for c in root.children):
            continue
        subjects = [c for c in root.children if c.dep_ in {"nsubj", "nsubjpass"}]
        if len(subjects) != 1 or subjects[0].i > root.i or not _is_the_thing(subjects[0], head, words, qualifier):
            continue
        found += [(said, published) for said in _said_by(root, head)]
    return found


def definitions_in(text: str, head: Any, words: Sequence[Any], qualifier: Sequence[Any] = ()) -> list[tuple[str, str]]:
    """Each sentence of a page that says what the thing is, with the class it puts it in: (class, sentence), in the
    page's order."""
    return [(said.noun, sentence) for said, sentence in said_of_it(text, head, words, qualifier) if said.verb == "be"]


def _sense_words(text: str, qualifier: Sequence[Any]) -> tuple[str, ...] | None:
    """Keep the actual words that qualify this name, even from outside the deciding sentence."""
    if not qualifier:
        return ()
    from core.language.english_grammar import parse

    page = parse(" ".join(str(text or "")[:_READ].split()))
    if page is None:
        return None
    words = [(_keys(token), token.text) for token in page]
    evidence = []
    for term in qualifier:
        keys = _keys(term)
        witness = next((text for forms, text in words if forms & keys), None)
        if witness is None:
            return None
        evidence.append(witness)
    return tuple(evidence)


def what_they_say_of_it(question: str, readings: Sequence[SourceReading]) -> AnswerEvidence | None:
    """What two independent sources both say of the thing a bare name asks about: what it is, and failing that what it
    does or what is done with it. None where the question is not a bare name, or no two say one thing."""
    from core.epistemics.checked_answer import AnswerEvidence, _publication_reading, publication_text
    from core.epistemics.what_she_has_verified import (
        INCONCLUSIVE,
        SUPPORTED,
        VERIFIED,
        Attestation,
        _assess,
    )

    thing = thing_named(question)
    if thing is None or len(readings) < 2:
        return None
    head, words, qualifier = thing
    today = time.strftime("%Y-%m-%d")
    pages: list[tuple[SourceReading, list[tuple[Said, str]], tuple[str, ...]]] = []
    for reading in readings:
        if (material := publication_text(reading, today)) is None:
            continue
        # A stale or off-topic document can connect two copies, even
        # though it cannot establish an answer to this question.
        applicable = reading.scope == "timeless" or reading.read_at == today
        found = []
        sense = _sense_words(material, qualifier) if applicable else None
        if sense is not None:
            found = said_of_it(material, head, words, qualifier)
        pages.append((reading, found, sense or ()))
    first: dict[Said, int] = {}
    for _reading, found, _sense in pages:
        for position, (said, _sentence) in enumerate(found):
            first[said] = min(position, first.get(said, position))

    def bearing_out(claim: Said) -> list[tuple[SourceReading, str, tuple[str, ...]]]:
        return [(reading, next((sentence for said, sentence in found if said.bears_out(claim)), ""), sense)
                for reading, found, sense in pages]

    # What it is comes before what it does. Of those, what the most sources bear out, and then what is said soonest.
    ranked = sorted(first, key=lambda claim: (claim.verb != "be", -sum(bool(q) for _, q, _ in bearing_out(claim)), first[claim]))
    settled: list[tuple[Said, AnswerEvidence]] = []
    for claim in ranked:
        observed, timeless = [], []
        witnesses = {}
        for reading, quote, sense in bearing_out(claim):
            row = Attestation.from_publication(reading, SUPPORTED if quote else INCONCLUSIVE, quote)
            if quote:
                witnesses[row] = sense
            observed.append(row)
            timeless.append(row if reading.scope == "timeless" else replace(row, verdict=INCONCLUSIVE))
        assessment = _assess(observed)
        if assessment.status != VERIFIED:
            continue
        lasting = _assess(timeless)
        valid_on = "" if lasting.status == VERIFIED else today
        basis = lasting.basis if lasting.status == VERIFIED else assessment.basis
        evidence = tuple(_publication_reading(question, row, timeless=row in timeless, sense_words=witnesses[row])
                         for row in basis)
        said = claim.noun if claim.verb == "be" else " ".join(part for part in (claim.verb, claim.link, claim.noun) if part)
        settled.append((claim, AnswerEvidence(question, evidence[0].excerpt, evidence, valid_on, candidate=said)))
    # Every source that says it is a bird bears out that it is a vertebrate, and one more may say only that. The most
    # particular thing two of them say is the answer. Two names of one thing (mollusc, mollusk) bear each other out.
    return next((answer for claim, answer in settled
                 if not any(other.bears_out(claim) and not claim.bears_out(other) for other, _ in settled)), None)
    return None
