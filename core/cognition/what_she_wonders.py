"""The questions a text raises, and which of them could be found out by looking, without the conversation.

Until 7 December 2026 a sentence of her reply was kept as a question she was curious about when it came before a question
mark, ran 16 to 199 characters, and held "what", "how", "why", "wonder" or "curious". "What would you like to do next?"
was kept, "Why does ice float on water?" was not (her whole reply had to run past 30 characters), and nothing ever answered
what was kept. A question is read here by its grammar and its meaning:

- A sentence is a question when it ends in a question mark or puts its question word or its helper first, as her reader
  of what she is asked reads one (core/language/what_she_is_asked_to_do.py). One that ends in an exclamation mark
  exclaims ("How lovely to hear from you!").
- A sentence also raises a question when its speaker says she does not know the answer to a clause it holds: "I wonder
  whether crows can recognise faces", "I'd love to know why the sky turns red". Which clauses those are is read by her
  reader of entailment (core/epistemics/what_her_record_refutes.py): the sentence is held against "<the speaker> do not
  know <the clause>". "I know how the engine works" contradicts that, and "I think octopuses are clever" does not follow
  from it. Only a clause whose speaker is the one saying it is asked, since a question is raised by whoever lacks it.
- Whom a question is put to is read off the grammar of person and of pointing (spaCy's morphology), so no word is
  listed. A word of the first or second person puts it to the people talking ("what would you like", "did I get it
  right"). A word that points, or a pronoun of the third person with nothing before it in the question to stand for
  ("why did that happen", "did they fix it"), leans on what was said, as does a question that names nothing, no thing,
  name or number ("what happened?", "why not?", "isn't that strange?"), since there is then nothing to look up but
  what is at hand. Otherwise it is about the world, and the words it is in are all there is to look it up by.

A question of hers about the world is kept as one she is wondering (KnowledgeGraph.ask_question) and held open in her
inquiries (core/epistemics/inquiry_engine.py InquiryEngine.wonder), whose research answers it there once her sources
settle it. Questions put to the people talking, or leaning on what was said, are not something to look up.

Measured 7 December 2026 on 32 sentences written for the purpose before this was designed, and on 60 written then and
read once after it was settled (~/.aura/claude-workbench/measure/questions_raised.py): of the questions about the world,
the rule it replaces kept 2 of 9 and 4 of 18, and kept 3 and 2 that were not; this reads 9 of 9 and 17 of 18, and one
that is not ("we should check whether the door is locked", where the door is one at hand). Without her reader of
entailment it reads 5 of 9 and 12 of 18 and none that is not. Where it does no better: a door, a bridge or a shop named
with "the" and meant as the one at hand reads as the world; a question someone else is said not to know ("nobody seems to
know why we yawn") is not read, nor one stated as a question ("the question is whether"); and "whatever you decide"
reads as a question. One rule was dropped after the second set was read, since a parse that made "anemones" the root
of "why do anemones close when touched?" left it no verb: a question with no verb of its own leaned on what was said.
Both sets read the same without it.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("Aura.WhatSheWonders")

__all__ = ["THE_PEOPLE_TALKING", "THE_WORLD", "WHAT_WAS_SAID", "RaisedQuestion", "hold_what_she_wonders",
           "questions_raised"]

#: Whom a question is put to.
THE_WORLD = "the world"
THE_PEOPLE_TALKING = "the people talking"
WHAT_WAS_SAID = "what was said"

#: The longest text read for its questions, in characters: a reply or a reflection, never a document.
A_TEXT_READ = 8_000

#: A reading of (premise, hypothesis): "entailment", "neutral", "contradiction", or None where it cannot be read.
Reads = Callable[[str, str], "str | None"]


@dataclass(frozen=True, slots=True)
class RaisedQuestion:
    """A question a text raises: its words, where they are, whether it was put as a question or held in a sentence
    that says its speaker does not know it, and whom it is put to."""

    words: str
    at: tuple[int, int]
    embedded: bool
    put_to: str


def _the_reader_of_entailment(premise: str, hypothesis: str) -> str | None:
    from core.epistemics.what_her_record_refutes import reading_of

    return reading_of(premise, hypothesis)


#: What stands as a clause's subject, "there" in "is there life on Mars?" among them.
_SUBJECTS = ("nsubj", "nsubjpass", "csubj", "csubjpass", "expl")


def _subject(verb: Any) -> Any | None:
    return next((child for child in verb.children if child.dep_ in _SUBJECTS), None)


#: The parts of speech that name something: a thing, a name, a number.
_NAMING = ("NOUN", "PROPN", "NUM")


def _put_to(words: list[Any]) -> str:
    """Whom a question of ``words`` is put to, by the grammar of its persons and of what its words point at."""
    nouns: list[Any] = []
    for word in words:
        morph = word.morph
        if word.pos_ in ("PRON", "DET") and set(morph.get("Person")) & {"1", "2"}:
            return THE_PEOPLE_TALKING
        if "Dem" in morph.get("PronType") and word.dep_ != "expl":
            return WHAT_WAS_SAID
        if word.pos_ == "PRON" and "3" in morph.get("Person") and word.dep_ != "expl":
            number = set(morph.get("Number"))
            if not any(number & set(noun.morph.get("Number")) for noun in nouns):
                return WHAT_WAS_SAID
        if word.pos_ in ("NOUN", "PROPN"):
            nouns.append(word)
    return THE_WORLD if any(word.pos_ in _NAMING for word in words) else WHAT_WAS_SAID


def _a_direct_question(sentence: Any) -> bool:
    from core.language.what_she_is_asked_to_do import _a_question

    return not sentence.text.rstrip().endswith("!") and _a_question(sentence)


def _speaker_of(clause: Any) -> Any | None:
    """Who says the clause: the subject of the first predicate above it that has one."""
    for head in clause.ancestors:
        if head.pos_ in ("VERB", "AUX", "ADJ"):
            subject = _subject(head)
            if subject is not None:
                return subject
    return None


def _clauses_of_not_knowing(sentence: Any, reads: Reads) -> list[Any]:
    """The clauses of a statement whose speaker says she does not know them, read by her reader of entailment."""
    out = []
    for clause in sentence:
        if clause.dep_ not in ("ccomp", "pcomp") or clause.pos_ not in ("VERB", "AUX"):
            continue
        speaker = _speaker_of(clause)
        if speaker is None or "1" not in speaker.morph.get("Person"):
            continue
        words = clause.doc[clause.left_edge.i:clause.right_edge.i + 1].text.strip()
        if reads(sentence.text.strip(), f"{speaker.text} do not know {words}.") == "entailment":
            out.append(clause)
    return out


def questions_raised(text: str, *, reads: Reads | None = None) -> list[RaisedQuestion] | None:
    """The questions ``text`` raises, each with whom it is put to; [] where it raises none; None where it cannot be
    read. ``reads`` is the reader of entailment, her own by default; where it cannot be loaded, only questions put as
    questions are read."""
    from core.language.english_grammar import parse

    words = str(text or "").strip()
    if not words:
        return []
    if len(words) > A_TEXT_READ:
        return None
    doc = parse(words)
    if doc is None:
        return None
    reads = reads or _the_reader_of_entailment
    out: list[RaisedQuestion] = []
    for sentence in doc.sents:
        tokens = [token for token in sentence if not token.is_space]
        if not tokens:
            continue
        if _a_direct_question(sentence):
            start, end = tokens[0].idx, tokens[-1].idx + len(tokens[-1].text)
            out.append(RaisedQuestion(words[start:end], (start, end), False, _put_to(tokens)))
            continue
        for clause in _clauses_of_not_knowing(sentence, reads):
            span = doc[clause.left_edge.i:clause.right_edge.i + 1]
            start, end = span.start_char, span.end_char
            out.append(RaisedQuestion(words[start:end], (start, end), True, _put_to(list(span))))
    return out


async def hold_what_she_wonders(text: str, *, knowledge: Any, inquiries: Any) -> list[str]:
    """The questions about the world a text of hers raises, each kept in ``knowledge`` as one she is wondering and held
    open in ``inquiries`` until her sources settle it. Read off the event loop: her reader of entailment may load."""
    raised = await asyncio.to_thread(questions_raised, text)
    wondered = list(dict.fromkeys(" ".join(one.words.split()) for one in raised or () if one.put_to == THE_WORLD))
    for question in wondered:
        if knowledge is not None:
            await asyncio.to_thread(knowledge.ask_question, question)
        if inquiries is not None:
            await inquiries.wonder_async(question)
    return wondered
