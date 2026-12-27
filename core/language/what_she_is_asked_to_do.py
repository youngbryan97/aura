"""The parts of what a person said that ask her to act, read from the grammar of who is to act.

Naming a game, an app or a page in a sentence does not ask her to open it. "I think you got 2048 in 968 moves. What
are the chances I can beat you?" names a game she plays, and on 19 November 2026 it opened 2048 and she started
playing: the recogniser that reads a goal to keep at (watched_goal) found the game, and nothing asked whether the
person had asked her to do anything. Whether a sentence is an instruction is not in its words but in its grammar:
who is to act, and how the sentence puts it to her.

A clause asks her to act when the one who is to act is her:

- an imperative, whose missing subject is the person addressed ("beat Stockfish for me", "open Notes"),
- a request put to her as a question with a modal ("can you open Safari", "would you play it"), not a question
  about what she thinks ("do you think you could beat it" asks for an opinion, through "do"),
- what the speaker wants her to do ("I want you to play", "you should look them up").

A clause whose subject is the speaker or someone else, a report of what was done, or a question about chances,
reasons or opinions asks her nothing; the game or app named in it is what is being talked about. The dependency
parse that reads this is the one her claims checking already uses (core/epistemics/acts_she_claims.py).
"""
from __future__ import annotations

import functools
import logging
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from core.language.action_authority import action_source
from core.language.english_grammar import parse as _parse
from core.language.typography import quotation_spans

logger = logging.getLogger("Aura.WhatSheIsAsked")

__all__ = ["JointActionQuestion", "act_named_in", "asks_her_of_an_act", "her_act_named_by_a_noun", "puts_a_question", "sentences_of", "words_asked_in", "words_of_the_act", "asked_clause", "asks_only_to_be_in", "asks_to_end", "asks_to_go_on_with", "grammatical_move", "joint_action_questions", "referential_action_predicate",
           "a_yes_or_no_answers", "says_what_is_due", "the_acts_asked_of_her", "the_parts_that_ask_her", "the_sentences_that_ask_her",
           "the_verbs_asked_of_her"]


def _person(token: Any) -> str:
    person = token.morph.get("Person") if token is not None else ()
    return person[0] if person else ""


def _subject(verb: Any) -> Any | None:
    return next((c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), None)


def _the_addressee(token: Any) -> bool:
    return token is not None and _person(token) == "2"


def _joined_by(verb: Any) -> str:
    """The word that joins a verb to what it goes on from. In a list that is the one before the last of them, so the comma
    in "move, rename or delete" is an "or". "" where there is only a comma."""
    joins = [t.lemma_.lower() for t in verb.doc[verb.head.i + 1:verb.i] if t.dep_ == "cc" and t.head.i == verb.head.i]
    if joins:
        return joins[-1]
    after = next((c for c in verb.children if c.dep_ == "conj" and c.i > verb.i), None)
    return _joined_by(after) if after is not None else ""


def _told_not_to(verb: Any) -> bool:
    """Whether this verb is one that is not to be done: it is denied, or it goes on from one that is.

    "Don't open or delete it" denies both, and "don't move, rename or delete it" all three. A verb with a subject or a
    helper of its own ("and do close it"), or after "but" or a comma alone ("don't copy it, move it"), is its own. Until 1 December 2026 a verb joined to one asked for
    was asked for too, with its own "don't"; and one joined to a verb that was denied was an order."""
    if any(c.dep_ == "neg" for c in verb.children):
        return True
    before = _goes_on_from(verb)
    return before is not None and _told_not_to(before)


def _bare(verb: Any) -> bool:
    """Whether a verb stands with no doer and no time. Her grammar can take the middle of a list for the present: "count" in "she would
    lock the shed, count the money, and go home"."""
    return bool(verb.tag_ == "VB" or (verb.tag_ == "VBP" and verb.dep_ == "conj" and _subject(verb) is None))


def _of_another(told: Any) -> bool:
    """Whether a clause tells what some other person did: "Ruth made a list". It names neither the one who speaks nor the one spoken to."""
    doer = _subject(told)
    if told.tag_ != "VBD" or doer is None or not (doer.pos_ == "PROPN" or (_person(doer) == "3" and doer.lemma_.lower() != "it")):
        return False
    return not any(_person(word) in ("1", "2") for word in told.sent if word.pos_ == "PRON")


def _is_told(verb: Any) -> bool:
    """Whether a bare verb is part of what is told, though it has nobody to do it.

    "Ruth made a list: find the key, ask Lena" gives what was on her list. "Open the door too fast, and the bell rang" says what
    came of it, and what came of an order is not known yet: "open the door, and I'll come in" is one."""
    doc, start = verb.doc, verb.sent.start
    colon = next((at for at in range(verb.i - 1, start, -1) if doc[at].text == ":"), None)
    if colon is not None and any(_of_another(doc[at]) for at in range(start, colon)):
        return True
    return any(c.dep_ == "conj" and c.tag_ == "VBD" and _came_of_it(c) for c in verb.children)


def _came_of_it(told: Any) -> bool:
    """Whether a clause opens with an "and" and has a named thing for its doer, as "and the bell rang" does. A "he" there can be somebody
    the order is about: "write a song about a man who rents a room, and he hated it"."""
    before = told.left_edge.i - 1
    doer = _subject(told)
    return doer is not None and doer.pos_ in ("NOUN", "PROPN") and before > told.head.i and told.doc[before].lemma_.lower() == "and"


def _begins_its_list(verb: Any, told: Any) -> Any | None:
    """The first of a list of acts that this one stands in: "write" for "send" in "he decided to write a note, send it to Oscar, and go
    home". Her grammar hangs "send" on "decided" there, which it cannot go on from, since one is told and the other is bare.

    None after what somebody says of himself now: "I need to leave, set an alarm and close the door" ends in two orders."""
    if not _bare(verb) or told.tag_ not in ("VBD", "VBZ", "VBP") or (told.tag_ != "VBD" and _person(_subject(told)) == "1"):
        return None
    return next((word for word in told.children if word.dep_ in ("xcomp", "ccomp") and _bare(word) and told.i < word.i < verb.i), None)


def _goes_on_from(verb: Any) -> Any | None:
    """The verb whose doer and helper this one shares: "close" goes on from "open" in "he could open it and close it". None where it has a
    doer or a helper of its own, or only a comma or a "but" before it."""
    if verb.dep_ != "conj" or _subject(verb) is not None or any(c.dep_ in ("aux", "auxpass") for c in verb.children):
        return None
    if _joined_by(verb) not in ("and", "or", "nor"):
        return None
    # A verb in a list can be read as a name, as "rename" is there. What that goes on from is what this does.
    at = verb.head
    while at.pos_ not in ("VERB", "AUX") and at.head.i != at.i and at.dep_ not in _HANGING:
        at = at.head
    return _begins_its_list(verb, at) or at


def _puts_to_her(verb: Any, *, include_denied: bool = False) -> bool:
    """Whether this act is put to her, on its own or by what it goes on from.

    A bare verb after "and" looks like an order: "leave the key" in "he could open the shed and leave the key". It has the
    doer and the helper of the verb before it, so it is asked where that one is, or something that one hangs from. Until
    26 December 2026 the second half of every such sentence in a story was an order."""
    if _bare(verb) and _is_told(verb):
        return False
    before = _goes_on_from(verb)
    if before is None or not _bare(verb) or not _bare(before):
        head = verb
        while head.dep_ == "conj" and head.head is not head:
            head = head.head
        return _asks_her(verb, include_denied=include_denied) or (
            verb is not head and _subject(verb) is None and _asks_her(head, include_denied=include_denied))
    while True:
        if before.dep_ == "conj":
            return _puts_to_her(before, include_denied=include_denied)
        # "Close the window and lock the door, it's raining": the order stands first and the rest hangs it under itself.
        if (before.dep_ == "ROOT" or before.left_edge.i == before.sent.start) and _asks_her(before, include_denied=include_denied):
            return True
        if before.dep_ == "ROOT":
            return False
        if _requested_complement(before.head) is before:
            return True
        before = before.head


def _requested_complement(verb: Any) -> Any | None:
    """Read a speaker's directed act without turning an embedded question into one."""
    if _person(_subject(verb)) != "1":
        return None
    recipient = next((word for word in verb.children if word.dep_ in ("dobj", "obj")), None)
    acts = []
    for child in verb.children:
        if child.dep_ not in ("xcomp", "ccomp") or child.pos_ not in ("VERB", "AUX") or child.tag_ != "VB":
            continue
        if not _the_addressee(_subject(child) or recipient):
            continue
        clause = child.doc[child.left_edge.i:child.right_edge.i + 1]
        if not _interrogative(clause, child):
            acts.append(child)
    return acts[0] if len(acts) == 1 else None


def _asks_her(verb: Any, *, include_denied: bool = False) -> bool:
    """Whether this verb's clause puts an act to the person addressed."""
    subject = _subject(verb)
    auxiliaries = [c for c in verb.children if c.dep_ in ("aux", "auxpass")]
    if not include_denied and any(c.dep_ == "neg" for c in verb.children):
        return False  # "don't open it" asks her not to act
    if subject is None and verb.tag_ == "VB" and all(a.tag_ == "VB" or (a.tag_ == "VBP" and a.lemma_ == "do") for a in auxiliaries):
        # An imperative: the one to act is the one addressed. A helper in its bare form belongs to it ("go play
        # chess"); a tensed or modal one makes it a statement or a question. "Do" with nobody to do it is an order's
        # own, and her grammar calls the one in "don't" present. Until 19 December 2026 "do not delete the file" was
        # read as a thing she was told not to do and "don't delete the file" as nothing at all.
        return True
    if subject is None and verb.tag_ == "VBP" and not auxiliaries and any(
            c.dep_ == "parataxis" and c.i < verb.i and _subject(c) is not None for c in verb.children):
        # "I mean keep playing": the "I" is the aside's. A verb in the present with nobody to do it is an order. LIVE
        # 13 December 2026 those words asked her for nothing.
        return True
    if _the_addressee(subject):
        # A modal with an open question operand asks for information about
        # the act. Modal inversion by itself can instead direct the listener.
        modal = next((aux for aux in auxiliaries if aux.tag_ == "MD"), None)
        return modal is not None and not any(
            token.i < modal.i and token.tag_ in _QUESTION_WORD_TAGS
            for argument in verb.children if argument.dep_ not in (*_HANGING, "conj")
            for token in argument.subtree
        )
    return _requested_complement(verb) is not None


#: Clauses that hang off the act asked: what it is said of, when, or what condition ends it. They are not the act;
#: "Remember when you played 2048" asks her to remember, and the game is in what is remembered.
_HANGING = ("advcl", "ccomp", "relcl", "acl", "csubj", "parataxis")


def asked_clause(verb: Any) -> list[Any]:
    """The words of the act asked: the verb's subtree without clauses conjoined to it (read on their own) and
    without the clauses that hang off it. A bare verb with a subject of its own after the one asked ("let me look at a
    position", "help me find the file", "make it play faster") is no clause hanging off the act: it is what the act is
    for, and is kept. LIVE 5 December 2026 "Let me look at a position" was read as asking "Let"."""
    skip = {t.i for c in verb.children
            if ((c.dep_ == "conj" and c.pos_ in ("VERB", "AUX")) or c.dep_ in _HANGING) and not _what_it_lets_be_done(c)
            for t in c.subtree}
    return [t for t in verb.subtree if t.i not in skip]


def _clause_text(verb: Any) -> str:
    return " ".join(t.text for t in asked_clause(verb)).strip()


def _what_it_lets_be_done(clause: Any) -> bool:
    """Whether a clause under the verb asked is a bare verb with its own subject, joined by nothing: the act it lets,
    helps or makes be done ("me look", "it play"), not one said of it ("that you won", "when you played")."""
    return (clause.dep_ == "ccomp" and clause.tag_ == "VB" and _subject(clause) is not None
            and not any(c.dep_ in ("mark", "aux", "auxpass") and c.tag_ != "TO" for c in clause.children))


def the_parts_that_ask_her(text: str) -> list[str] | None:
    """The clauses of ``text`` that ask her to act, in order; [] when none does; None when it cannot be read."""
    words = str(text or "").strip()
    if not words:
        return []
    doc = _parse(words)
    if doc is None:
        return None
    source = action_source(words)
    asked: list[str] = []
    for sentence in doc.sents:
        for verb in sentence:
            if verb.pos_ not in ("VERB", "AUX") or verb.dep_ not in ("ROOT", "conj") or _told_not_to(verb):
                continue
            if not source.allows(verb.idx, verb.idx + len(verb.text)):
                continue
            # A verb conjoined to one that asks her ("open Notes and write") is asked too, unless it has a subject of
            # its own.
            if _puts_to_her(verb):
                asked.append(_clause_text(verb))
    return asked


def _forbidden_before_its_reason(verb: Any) -> bool:
    """Whether this is "don't" and its act at the head of a sentence that goes on to say why: "Don't open it, I'm still on a call".

    Her grammar hangs the first half under the second there, so the act is no root of its own."""
    return (verb.dep_ in _HANGING and verb.left_edge.i == verb.sent.start and any(c.dep_ == "neg" for c in verb.children)
            and not any(c.dep_ == "mark" for c in verb.children) and _asks_her(verb, include_denied=True))


def _acts_in(doc: Any, *, denied: bool = False, imagined: bool = False) -> Iterator[Any]:
    """The verb of each act that is asked of her, in order. With ``imagined``, also those she is only asked to suppose."""
    source = action_source(doc.text) if not denied and not imagined else None
    for verb in doc:
        if verb.pos_ not in ("VERB", "AUX"):
            continue
        if denied and _forbidden_before_its_reason(verb):
            yield verb
            continue
        if verb.dep_ not in ("ROOT", "conj") or (not denied and _told_not_to(verb)):
            continue
        if not _puts_to_her(verb, include_denied=denied):
            continue
        # "I want you to water it": the act is the one that is wanted, unless that is the one denied.
        wanted = _requested_complement(verb)
        act = wanted if wanted is not None else verb
        if (_told_not_to(act) or _told_not_to(verb)) == denied:
            if source is None or source.allows(act.idx, act.idx + len(act.text)):
                yield act


#: What a verb's dependents are that are not what it acts on: who acts, its helpers, the acts joined to it, a word of
#: courtesy, the marks between.
_NOT_WHAT_IT_ACTS_ON = ("nsubj", "nsubjpass", "aux", "auxpass", "neg", "conj", "cc", "punct", "intj", "mark", "dep")
#: The kinds of word that are something to act on or to do: a thing, a name, an act, a number.
_SOMETHING = ("NOUN", "PROPN", "VERB", "NUM")


def _letters(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _the_words_naming(doc: Any, name: str) -> set[int]:
    """The places of the words in ``doc`` that together are ``name``, as one run of words; none where no run is."""
    for start in range(len(doc)):
        joined = ""
        for end in range(start, len(doc)):
            joined += _letters(doc[end].text)
            if joined == name:
                return set(range(start, end + 1))
            if not name.startswith(joined):
                break
    return set()


def asks_only_to_be_in(text: str, name: str) -> bool | None:
    """Whether the act asked in ``text`` asks of the thing called ``name`` only that she be in it, and nothing to be done
    there: with the words naming it set apart, its verb has nothing left to act on. "Open En Croissant", "go to Safari"
    and "bring up Spotify" are done once she is in it; "start a fresh game of chess in En Croissant", "use Keynote to make
    a slide" and "search Safari for the weather" are not. None where the act or the name cannot be found in it.

    LIVE 5 December 2026 "start a fresh game of chess in En Croissant against Stockfish" was set aside as done for naming
    the application she was in, and the control "Start game" was weighed against "play it through to the end" alone:
    she pressed "Unlimited", then the window's own zoom button, beside a game set up and waiting to be started."""
    target = _letters(name)
    doc = _parse(str(text or "")) if target else None
    if doc is None:
        return None
    verb = next(_acts_in(doc), None)
    named = _the_words_naming(doc, target)
    if verb is None or not named:
        return None
    return not any(token.pos_ in _SOMETHING and token.i not in named
                   for child in verb.children if child.dep_ not in _NOT_WHAT_IT_ACTS_ON
                   for token in child.subtree)


def denied_predicates(document: Any) -> frozenset[int]:
    """Dependency indices of the acts the person directed Aura to omit."""
    return frozenset(act.i for act in _acts_in(document, denied=True))


def directed_predicates(document: Any) -> frozenset[int]:
    """Predicates of acts directed at the listener in this dependency reading."""
    return frozenset(act.i for act in _acts_in(document))


def suppositions_put_to_her(document: Any) -> frozenset[int]:
    """Predicates that ask the listener to take something as so. What they describe can be worked out, and is never an act to do.

    The acts of an imagined situation are withheld from whatever would do them (core/language/action_authority.py), and
    "Suppose I have four ropes" was withheld from the arithmetic with them (23 December 2026)."""
    return frozenset(act.i for act in _acts_in(document, imagined=True) if act.lemma_ in {"assume", "imagine", "posit", "suppose"})


def named_direct_results(said: str, actions: Collection[str], *, only_one_act: bool = False) -> frozenset[str]:
    """Read the noun objects of specified acts, with their coordinated alternatives.

    "Make me an app" has the form of "make me a captain", and the parser reads both that way: what is made is then the clause's own
    noun, and who it is for is that noun's subject. In both of them the noun is what the act brings about."""
    document = _parse(said) if said.strip() else None
    if document is None or denied_predicates(document):
        return frozenset()
    acts = directed_predicates(document)
    if only_one_act and len(acts) != 1:
        return frozenset()
    quoted = quotation_spans(said, include_unclosed=True)

    def is_quoted(word: Any) -> bool:
        return any(start <= word.idx < end for start, end in quoted)

    return frozenset(
        noun.lemma_
        for index in acts if (verb := document[index]).lemma_ in actions and not is_quoted(verb)
        for result in verb.children if result.dep_ in {"obj", "dobj", "oprd", "attr", "ccomp"} and result.pos_ == "NOUN"
        for noun in (result, *result.conjuncts) if not is_quoted(noun)
    )


def requested_predicates(document: Any) -> frozenset[int]:
    """Dependency indices of predicates in direct acts or direct questions.

    A subordinate report or an introductory noun cannot authorize what its
    words happen to resemble. Negated predicates supply no direct act.
    """
    asked = set(directed_predicates(document))
    for sentence in document.sents:
        # A comma can join an initial imperative to a direct question. The
        # parser may attach that first clause as an adjunct of the question.
        # Check whether the complete preceding constituent independently
        # parses as an instruction, rather than treating adjuncts as acts.
        for child in sentence.root.children:
            if child.dep_ not in ("advcl", "parataxis") or child.left_edge.i != sentence.start:
                continue
            right = child.right_edge.i + 1
            if right >= sentence.end or document[right].text != ",":
                continue
            clause = document[sentence.start:right]
            parsed = _parse(clause.text)
            if parsed is not None and any(act.idx == child.idx - clause.start_char for act in _acts_in(parsed)):
                asked.add(child.i)
    asked.update(
        sentence.root.i
        for sentence in document.sents
        if _a_question(sentence) and not _told_not_to(sentence.root)
    )
    source = action_source(document.text)
    return frozenset(i for i in asked if source.allows(document[i].idx, document[i].idx + len(document[i].text)))


def the_verbs_asked_of_her(text: str) -> list[str] | None:
    """The verb of each act ``text`` asks her for, as a dictionary has it, in order: "could you water the fern and not
    cut it" asks for "water". [] when it asks for none; None when it cannot be read."""
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return None if words else []
    return [act.lemma_.lower() for act in _acts_in(doc)]


def the_acts_asked_of_her(text: str) -> list[str] | None:
    """Each act ``text`` asks her for, in its own words and in order, without who is to do it and what helps the verb:
    "could you water the fern" asks for "water the fern". [] when it asks for none; None when it cannot be read."""
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return None if words else []
    quoted = quotation_spans(words)
    asked: list[str] = []
    for act in _acts_in(doc):
        if any(start <= act.idx < stop for start, stop in quoted):
            continue
        left_out = {t.i for c in act.children if c.dep_ == "conj" or c.dep_ in _HANGING for t in c.subtree}
        left_out |= {c.i for c in act.children if c.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass", "cc", "punct", "mark", "intj")}
        said = "".join(t.text_with_ws for t in act.subtree if t.i not in left_out).strip(" ,;.!?")
        if said:
            asked.append(said[:1].upper() + said[1:])
    return asked


def referential_action_predicate(text: str) -> str | None:
    """Read a direct request whose only operand refers back to something already named."""
    document = _parse(text) if text.strip() else None
    if document is None:
        return None
    acts = tuple(_acts_in(document))
    if len(acts) != 1:
        return None
    act, = acts
    if any(start <= act.idx < stop for start, stop in quotation_spans(text)):
        return None
    if any(_told_not_to(root) and (_subject(root) is None or _the_addressee(_subject(root)))
           for sentence in document.sents if (root := sentence.root).pos_ in {"VERB", "AUX"}):
        return None
    # Keeping another complement or modifier would change the act being
    # replayed. This reading proves only a bare referential request.
    operands = [word for word in act.children if word.dep_ not in {"nsubj", "aux", "punct", "intj"}]
    if len(operands) != 1:
        return None
    operand, = operands
    if (operand.dep_ not in {"dobj", "obj"} or operand.pos_ != "PRON"
            or (_person(operand) != "3" and "Dem" not in operand.morph.get("PronType"))
            or any(not child.is_punct for child in operand.children)):
        return None
    return act.lemma_.casefold()


def asks_to_continue_unnamed_work(text: str) -> bool:
    """Read a complete continuation request that names no separate object or task."""
    document = _parse(text.strip()) if text.strip() else None
    if document is None or len(tuple(document.sents)) != 1:
        return False
    acts = tuple(_acts_in(document))
    if len(acts) != 1 or any(_acts_in(document, denied=True)):
        return False
    root, = acts
    quoted = quotation_spans(text.strip())
    if root != next(document.sents).root or any(start <= root.idx < stop for start, stop in quoted):
        return False

    def operands(verb: Any) -> list[Any]:
        return [word for word in verb.children if word.dep_ not in {"aux", "punct", "intj"}
                and not (word.dep_ == "nsubj" and _the_addressee(word))]

    def back_reference(word: Any) -> bool:
        return (word.pos_ == "PRON" and not any(not child.is_punct for child in word.children)
                and ("Neut" in word.morph.get("Gender") or "Dem" in word.morph.get("PronType")))

    def bare_do(verb: Any, words: list[Any]) -> bool:
        return (verb.lemma_ == "do" and len(words) == 1 and words[0].dep_ in {"obj", "dobj"}
                and back_reference(words[0]))

    words = operands(root)
    if root.lemma_ in {"continue", "resume"}:
        return not words or (len(words) == 1 and (
            words[0].dep_ in {"obj", "dobj"} and back_reference(words[0])
            or words[0].dep_ == "prt" and words[0].lemma_ == "on"
        ))
    if bare_do(root, words):
        return True
    if len(words) != 1:
        return False
    clause, = words
    if root.lemma_ == "keep" and clause.lemma_ == "go" and clause.tag_ == "VBG":
        complement = operands(clause)
        return (clause.dep_ == "xcomp" and not complement
                or clause.dep_ == "ccomp" and len(complement) == 1
                and complement[0].dep_ == "nsubj" and back_reference(complement[0]))
    if root.lemma_ == "let" and _what_it_lets_be_done(clause):
        subject = _subject(clause)
        return (
            subject.pos_ == "PRON" and subject.lemma_ == "us"
            and bare_do(clause, [word for word in operands(clause) if word != subject])
        )
    return False


def asks_to_go_on_with(text: str) -> list[str] | None:
    """What a request to go on with something names, each word of it as it was written, in small letters: "keep playing
    against Stockfish" names "stockfish". [] where it names nothing; None where ``text`` asks for anything else, or for
    more than that.

    Which verbs say that something goes on is read from what they mean (core/language/what_a_word_names.py). Most of
    them mean other things as well, so what is gone on with has to be something done: an act ("keep playing"), what
    comes after "with", or, for a verb most often met saying that something goes on, what it acts on ("continue the
    game"). "Keep the window open" goes on with nothing."""
    from core.language.what_a_word_names import says_it_goes_on

    document = _parse(text.strip()) if text.strip() else None
    if document is None or len(tuple(document.sents)) != 1 or any(_acts_in(document, denied=True)):
        return None
    acts = tuple(_acts_in(document))
    if len(acts) != 1 or any(start <= acts[0].idx < stop for start, stop in quotation_spans(text.strip())):
        return None
    verb, = acts
    # Kept as it is ("keep it open"), or asked for with something else besides ("... and open Notes").
    if any(c.dep_ in ("oprd", "acomp") for c in verb.children) or any(
            word.dep_ == "conj" and word.pos_ in ("VERB", "AUX") for word in document):
        return None
    particle = next((c for c in verb.children if c.dep_ in ("prt", "prep") and c.i == verb.i + 1
                     and says_it_goes_on(f"{verb.lemma_} {c.lemma_}") is not None), None)
    can, mostly = says_it_goes_on(f"{verb.lemma_} {particle.lemma_}" if particle is not None else verb.lemma_) or (False, False)
    again = verb.lemma_ == "resume" and particle is None
    if not (can or again):
        return None
    under = [c for c in (*verb.children, *(particle.children if particle is not None else ())) if c != particle]
    done = any(c.dep_ in ("xcomp", "pcomp") and c.tag_ == "VBG" for c in under)
    along = any(c.dep_ == "prep" and c.lemma_ == "with" for c in under)
    acted_on = any(c.dep_ in ("dobj", "obj") for c in under)
    says_so_alone = mostly or again or (particle is not None and not acted_on)
    if not (done or along or says_so_alone):
        return None
    return [word.text.casefold() for word in document
            if word.pos_ in ("NOUN", "PROPN", "NUM", "SYM") or word.like_url or word.like_email]


def asks_to_end(text: str, doing: str) -> bool:
    """Whether ``text`` asks her to put an end to ``doing``, work of hers given in the words it was asked for in.

    The verb is one that says something is ended (core/language/what_a_word_names.py). What it ends is the work where the
    request names nothing ("stop", "you can stop now", "stop it") or names only what the work's own words do ("stop
    playing", "quit the chess game"). "Stop the music" while she plays chess is about something else, and "don't stop"
    asks for no end."""
    from core.language.what_a_word_names import says_it_is_ended

    document = _parse(text.strip()) if text.strip() else None
    work = _parse(doing.strip()) if doing.strip() else None
    if document is None or work is None:
        return False
    source = action_source(text.strip())
    its_words = {word.lemma_.casefold() for word in work} | {word.text.casefold() for word in work}
    # "Let's stop" puts it to both of them, and what is let be done is the act.
    together = [clause for word in document if word.lemma_ == "let" and not _told_not_to(word) for clause in word.children
                if _what_it_lets_be_done(clause) and not _told_not_to(clause)
                and (who := _subject(clause)) is not None and who.lemma_ == "us"]
    for verb in (*_acts_in(document), *together):
        if not source.allows(verb.idx, verb.idx + len(verb.text)):
            continue
        particle = next((c for c in verb.children if c.dep_ == "prt"), None)
        if not says_it_is_ended(f"{verb.lemma_} {particle.lemma_}" if particle is not None else verb.lemma_):
            continue
        named = [word for word in verb.subtree if word != verb and word.pos_ in ("NOUN", "PROPN", "VERB")]
        if all(word.lemma_.casefold() in its_words or word.text.casefold() in its_words for word in named):
            return True
    return False


def act_named_in(clause: str, asked: str) -> bool:
    """Whether the act ``clause`` speaks of is named whole in ``asked``, the words a task was asked of her in.

    The act is the clause's own verb, reached from its root through what completes it ("I am unable to play chess"), with
    the things it is done to: the nouns and names below it and the words that say which they are, leaving out clauses of
    their own. It is named in ``asked`` where that verb and every one of those words are among its words. "I can't play a
    game against Stockfish" is named in "Play a game of chess against Stockfish in En Croissant"; "I can't beat
    Stockfish" is not, nor "I can't continue the current game" in "Continue the game against Stockfish", nor "I can't do
    that", which names nothing it is done to. A clause put as a condition ("if I can't read my own state") says nothing
    is so, and names no act here."""
    act = words_of_the_act(" ".join(str(clause or "").split()))
    if not act:
        return False
    its_words = words_asked_in(" ".join(str(asked or "").split()))
    return all(lemma in its_words or text in its_words for lemma, text in act)


@functools.lru_cache(maxsize=4096)
def words_of_the_act(clause: str) -> tuple[tuple[str, str], ...]:
    """The act ``clause`` speaks of, as ``act_named_in`` reads it: each of its words as (lemma, text), folded; none where
    it names no act."""
    document = _parse(clause.strip()) if clause.strip() else None
    if document is None:
        return ()
    act = next(iter(document.sents)).root
    while act.pos_ != "VERB":
        completing = next((c for c in act.children if c.dep_ in ("xcomp", "acomp", "ccomp")), None)
        if completing is None:
            return ()
        act = completing
    if any(child.dep_ == "mark" for child in act.children):
        return ()
    of_their_own = {word.i for child in act.children if child.dep_ in ("ccomp", "advcl", "conj", "parataxis", "relcl")
                    for word in child.subtree}
    done_to = [word for word in act.subtree if word.i not in of_their_own and word.pos_ in ("NOUN", "PROPN")]
    if not done_to:
        return ()
    which = [child for word in done_to for child in word.children if child.dep_ in ("amod", "compound", "nummod")]
    return tuple((word.lemma_.casefold(), word.text.casefold()) for word in (act, *done_to, *which))


@functools.lru_cache(maxsize=4096)
def puts_a_question(clause: str) -> bool:
    """Whether ``clause`` is put as a question: it opens with a question word, its helper comes before its subject, or it
    ends with a question mark."""
    words = " ".join(str(clause or "").split())
    document = _parse(words) if words else None
    if document is None:
        return False
    sentence = next(iter(document.sents))
    return _interrogative(sentence, sentence.root) or sentence[-1].text == "?"


@functools.lru_cache(maxsize=4096)
def asks_her_of_an_act(clause: str) -> bool:
    """Whether ``clause`` is a question put to her about an act of hers: it is put as a question, and the act
    ``words_of_the_act`` reads in it has the one spoken to as its subject, its own or that of the verb it completes.
    "Have you played Stockfish before?" and "Can you play chess?" are. "Has Stockfish played you?" is not, nor "Do you
    think I played Stockfish?", nor "You played Stockfish." """
    words = " ".join(str(clause or "").split())
    document = _parse(words) if words else None
    if document is None or not words_of_the_act(words):
        return False
    sentence = next(iter(document.sents))
    act = sentence.root
    if not puts_a_question(words):
        return False
    subject = _subject(act)
    while act.pos_ != "VERB":
        act = next((c for c in act.children if c.dep_ in ("xcomp", "acomp", "ccomp")), None)
        if act is None:
            return False
        subject = _subject(act) or subject
    return _the_addressee(subject)


@functools.lru_cache(maxsize=4096)
def her_act_named_by_a_noun(clause: str) -> tuple[tuple[str, str], ...]:
    """Where ``clause`` is a question that names an act of hers by a noun the one spoken to possesses ("How did your last
    game against Stockfish go?", "Is your essay on whales finished?"): that noun and the nouns and names below it, each as
    (lemma, text), folded, as ``act_named_in`` reads an act's words. The words that pick which one it was ("last",
    "first") are left out, since the record says which. () where it names none."""
    words = " ".join(str(clause or "").split())
    document = _parse(words) if words else None
    if document is None or not puts_a_question(words):
        return ()
    for word in next(iter(document.sents)):
        if word.pos_ in ("NOUN", "PROPN") and any(c.dep_ == "poss" and _person(c) == "2" for c in word.children):
            of_their_own = {w.i for c in word.children if c.dep_ in ("relcl", "acl") for w in c.subtree}
            below = [w for w in word.subtree if w.i != word.i and w.i not in of_their_own and w.pos_ in ("NOUN", "PROPN")]
            return tuple((w.lemma_.casefold(), w.text.casefold()) for w in (word, *below))
    return ()


@functools.lru_cache(maxsize=4096)
def words_asked_in(asked: str) -> frozenset[str]:
    """Every word of ``asked``, as written and as its lemma, folded."""
    request = _parse(asked.strip()) if asked.strip() else None
    if request is None:
        return frozenset()
    return frozenset({word.lemma_.casefold() for word in request} | {word.text.casefold() for word in request})


def sentences_of(text: str) -> tuple[str, ...]:
    """The sentences of ``text`` as her grammar splits them."""
    document = _parse(str(text or "").strip()) if str(text or "").strip() else None
    return tuple(sentence.text.strip() for sentence in document.sents if sentence.text.strip()) if document else ()


def task_status_target(text: str) -> str | None:
    """Read the complete reference in a question about an observed task outcome."""
    document = _parse(text.strip()) if text.strip() else None
    if document is None or len(tuple(document.sents)) != 1:
        return None
    sentence = next(document.sents)
    root = sentence.root
    subject = _subject(root)
    if (subject is None or not _interrogative(sentence, root)
            or any(child.tag_ == "MD" for child in root.children)
            or _told_not_to(root)):
        return None

    completion = root.lemma_ == "finish" or (root.lemma_ == "do" and root.tag_ == "VBN")
    outcome = root.lemma_ == "work" or (root.lemma_ == "go" and sentence[0].lemma_ == "how")
    progress = (root.lemma_ == "be" and sentence[0].lemma_ == "where"
                and any(child.dep_ == "prep" and child.lemma_ == "on" for child in root.children))
    if not (completion or outcome or progress):
        return None
    operands = [child for child in root.children if not child.is_punct and child != subject
                and child.dep_ not in {"aux", "auxpass"}
                and not (child.dep_ == "advmod" and child == sentence[0] and (outcome or progress))]
    target = None
    if operands:
        if len(operands) != 1 or not _the_addressee(subject):
            return None
        operand, = operands
        if operand.dep_ in {"dobj", "obj", "xcomp", "advcl"} and completion:
            target = operand
        elif progress and operand.dep_ == "prep" and operand.lemma_ == "on":
            targets = tuple(child for child in operand.children if child.dep_ in {"pcomp", "pobj"})
            if len(targets) == 1:
                target, = targets
        if target is None:
            return None
    elif _the_addressee(subject) and completion and not tuple(subject.children):
        return ""
    else:
        target = subject

    if target.pos_ == "PRON":
        return "" if not tuple(target.children) and (
            "Neut" in target.morph.get("Gender") or "Dem" in target.morph.get("PronType")
        ) else None
    return document[target.left_edge.i:target.right_edge.i + 1].text


def matches_task_status_target(target: str, goal: str) -> bool:
    """Compare an observed reference to an objective or its complete direct operand."""
    if target == goal:
        return True
    target_doc, goal_doc = _parse(target), _parse(goal)
    if target_doc is None or goal_doc is None:
        return False
    target_sentences, goal_sentences = tuple(target_doc.sents), tuple(goal_doc.sents)
    if len(target_sentences) != 1 or len(goal_sentences) != 1:
        return False
    reference, objective = target_sentences[0].root, goal_sentences[0].root
    if objective.pos_ != "VERB":
        return False

    def form(node: Any) -> tuple[str, ...]:
        return tuple(
            word.lemma_ if word == node and word.pos_ == "VERB" else word.text
            for word in node.subtree if not (word.text in {".", "?", "!"} and word == node.right_edge)
            and not (word.head == node and word.dep_ == "det")
        )

    if reference.lemma_ == objective.lemma_ and form(reference) == form(objective):
        return True
    if any(child.dep_ not in {"dobj", "obj", "punct", "intj", "aux", "nsubj"}
           for child in objective.children):
        return False
    objects = tuple(child for child in objective.children if child.dep_ in {"dobj", "obj"})
    return len(objects) == 1 and form(reference) == form(objects[0])


@dataclass(frozen=True, slots=True)
class JointActionQuestion:
    """The exact action and participants in a direct question."""
    action_span: tuple[int, int]
    addressee_span: tuple[int, int]
    speaker_span: tuple[int, int]


def joint_action_questions(text: str) -> tuple[JointActionQuestion, ...]:
    """Find direct questions that bind both participants to the same prospective act."""
    document = _parse(text)
    if document is None:
        return ()
    quoted = quotation_spans(text)
    found = []
    for sentence in document.sents:
        root = sentence.root
        addressee = _subject(root)
        if (not _a_question(sentence) or not _the_addressee(addressee)
                or _told_not_to(root)):
            continue
        # An inverted auxiliary puts the prospective act directly to the addressee.
        # An open why/how/when question asks about it without proposing an act.
        inverted = next((child for child in root.children if child.dep_ == "aux" and child.i < addressee.i), None)
        if inverted is None or any(token.tag_ in {"WDT", "WP", "WP$", "WRB"}
                                   for token in document[sentence.start:inverted.i]):
            continue
        acts = [child for child in root.children
                if child.dep_ == "xcomp" and child.tag_ == "VB" and _subject(child) is None]
        if not acts and any(child.dep_ == "aux" and child.tag_ == "MD" for child in root.children):
            acts = [root]
        for act in acts:
            if _told_not_to(act):
                continue
            speakers = [token for link in act.children if link.dep_ == "prep" and link.lemma_ == "with"
                        for token in link.children if token.dep_ == "pobj" and _person(token) == "1"
                        and token.morph.get("Number") == ["Sing"]]
            if len(speakers) != 1:
                continue
            speaker = speakers[0]
            start = sentence.start_char
            end = sentence.end_char
            if any(left < end and start < right for left, right in quoted):
                continue
            found.append(JointActionQuestion(
                (act.idx, act.idx + len(act.text)),
                (addressee.idx, addressee.idx + len(addressee.text)),
                (speaker.idx, speaker.idx + len(speaker.text)),
            ))
    return tuple(found)


def _is_due(verb: Any) -> bool:
    """Whether a finite verb says that something has to be so: "the lines must rhyme", "it needs to be short". What must
    already have been ("it must have rained") is a guess about the past, and nothing is owed for it."""
    said_as_due = any(c.tag_ == "MD" and c.lemma_.lower() in {"must", "shall", "should", "ought"} for c in verb.children)
    if said_as_due:
        return not any(c.dep_ == "aux" and c.lemma_ == "have" for c in verb.children)
    return (verb.lemma_ in {"have", "need"} and "Fin" in verb.morph.get("VerbForm")
            and any(c.dep_ == "xcomp" and any(t.tag_ == "TO" for t in c.children) for c in verb.children))


def says_what_is_due(text: str) -> bool | None:
    """Whether ``text`` states a requirement of some thing: "the note must be in lowercase", "it should have three parts".

    The same demand put as a command ("write it in lowercase") is an act asked of her, and ``the_acts_asked_of_her`` finds
    it. Put as a statement it asks for no act, and until 27 December 2026 nothing noticed it: a question with two such
    sentences after it was given the room of a question alone. What the speaker has to do, or somebody else, is news of
    them and asks nothing of a reply. None where it cannot be read."""
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return None if words else False
    quoted = quotation_spans(words)
    for sentence in doc.sents:
        if _a_question(sentence):
            continue
        for verb in sentence:
            if verb.pos_ not in {"VERB", "AUX"} or any(start <= verb.idx < stop for start, stop in quoted) or not _is_due(verb):
                continue
            who = _subject(verb)
            if who is None or not (who.pos_ == "PROPN" or _person(who) in {"1", "2"} or who.morph.get("Gender") in (["Masc"], ["Fem"])):
                return True
    return False


def the_questions_put_to_her(text: str, *, separate_clauses: bool = False) -> list[str] | None:
    """The sentences of ``text`` that ask her something as a question: "is there a file at /tmp/lock?". A statement
    ("she moved it") and a command ("don't move it") are not. [] when none does; None when it cannot be read.
    A caller checking answer coverage can ask for independently coordinated questions as separate clauses.
    """
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return None if words else []
    return [part for sentence in doc.sents if _a_question(sentence) and not _only_talk(sentence)
            for part in (_independent_questions(sentence) if separate_clauses else [sentence.text.strip()])]



def grammatical_move(text: str) -> str:
    """What the independent clauses establish about an utterance's form."""
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return ""
    quoted = quotation_spans(words)

    def spoken(token: Any) -> bool:
        return not any(start <= token.idx < stop for start, stop in quoted)

    sentences = [sentence for sentence in doc.sents if spoken(sentence.root)]
    if any(_a_question(sentence) for sentence in sentences):
        return "question"
    if any(spoken(verb) for verb in _acts_in(doc)):
        return "request"
    if any(_only_talk(sentence) for sentence in sentences):
        return "statement"
    return ""


_QUESTION_WORD_TAGS = ("WDT", "WP", "WP$", "WRB")


def question_operator(text: str) -> tuple[str, ...] | None:
    """Read the grammatical operator that marks the answer requested by a direct question."""
    document = _parse(text)
    if document is None:
        return None
    sentences = tuple(document.sents)
    if len(sentences) != 1 or not _a_question(sentences[0]):
        return None
    return tuple(token.lemma_ for token in sentences[0] if token.tag_ in _QUESTION_WORD_TAGS)


def _interrogative(clause: Any, root: Any) -> bool:
    first = next((token for token in clause if not token.is_punct), None)
    if first is not None and first.tag_ in _QUESTION_WORD_TAGS:
        return True
    subject = _subject(root)
    return subject is not None and any(
        child.dep_ in ("aux", "auxpass") and child.i < subject.i for child in root.children
    )


def independent_question_roots(sentence: Any) -> tuple[Any, ...]:
    """Find coordinated predicates with their own subject and interrogative grammar."""
    roots = [sentence.root]
    for root in roots:
        for child in root.children:
            if child.dep_ not in ("conj", "parataxis") or _subject(child) is None:
                continue
            clause = child.doc[child.left_edge.i:child.right_edge.i + 1]
            if _interrogative(clause, child):
                roots.append(child)
    return tuple(roots)


def _independent_questions(sentence: Any) -> list[str]:
    """Keep coordinated questions distinct when each carries its own interrogative grammar."""
    roots = independent_question_roots(sentence)
    if len(roots) == 1:
        return [sentence.text.strip()]

    root_ids = {root.i for root in roots}
    parts: dict[int, list[Any]] = {index: [] for index in root_ids}
    for token in sentence:
        if token.dep_ == "cc" and token.head.i in root_ids:
            continue
        owner = next((node.i for node in (token, *token.ancestors) if node.i in root_ids), None)
        if owner is not None:
            parts[owner].append(token)
    return ["".join(token.text_with_ws for token in parts[root.i]).strip(" ,;?") + "?"
            for root in sorted(roots, key=lambda token: parts[token.i][0].i)]


def _turned_round_for_a_yes_or_no(sentence: Any) -> Any | None:
    """What the sentence puts after its helper verb, as a yes-or-no question does: "ferry" in "did the ferry leave". None
    where it is no such question.

    One that opens on a finite helper and ends in a question mark is one however the rest was parsed: "Do penguins live at
    the pole?" was read as a noun with an adverb. A label may stand before it ("Question: did the ferry leave?"), and so may
    a phrase or a clause with its comma: "In winter, is the bridge closed?" was read for no question at all, and her "No" to
    one like it refused as too short, on 24 and 25 December 2026.
    """
    if sentence.text.rstrip().endswith("?"):
        for token in sentence:
            opens = token.i == sentence.start or token.nbor(-1).lower_ in (":", "\n", ",")
            if opens and token.pos_ == "AUX" and token.tag_ in (*_TENSED, "MD") and token.i + 1 < sentence.end:
                return token.nbor()
    root = sentence.root
    subject = next((c for c in root.children if c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj")), None)
    if subject is not None and (root.pos_ == "AUX" and root.i < subject.i or any(
            c.dep_ in ("aux", "auxpass") and c.i < subject.i for c in root.children)):
        return subject
    return None


def asks_openly(word: Any) -> bool:
    """Whether a question word asks for something itself: "why did it", "tell me what it is", "right, and why?". In "the
    man who left" and "when the bell rang" it only joins a clause on."""
    if word.tag_ not in _QUESTION_WORD_TAGS:
        return False
    verb = next((t for t in (word, *word.ancestors) if t.pos_ in ("VERB", "AUX")), None)
    return verb is None or verb.dep_ not in ("relcl", "advcl", "acl")


def _names_yes_and_no(tokens: Iterable[Any]) -> bool:
    """Whether a yes and a no are named as answers: "yes/no/maybe", "'Yes' if it holds and 'No' if not". The no of "no
    explanation" belongs to its noun, and that of "no longer" to its adverb."""
    words = {t.lower_ for t in tokens if t.lower_ == "yes" or t.lower_ == "no" and t.dep_ != "det" and not (
        t.i + 1 < len(t.doc) and t.nbor().tag_ in ("RBR", "JJR", "NN", "NNS"))}
    return len(words) == 2


def a_yes_or_no_answers(text: str) -> bool:
    """Whether a yes or a no is the whole of what ``text`` asks for.

    It is where the only thing asked is a question that turns its verb round, or whether something holds, or where a yes and
    a no are named as the answers. It is not where a question word asks for more ("is it, and why?"), where an act is asked
    for beside it, where the choice is another ("is it lead or iron?"), where it asks for the thing ("is there anything I
    should know?"), or where she is asked about herself: that is talk, and a bare yes is little to say. False where the
    text cannot be read.
    """
    words = str(text or "").strip()
    doc = _parse(words) if words else None
    if doc is None:
        return False
    quoted = quotation_spans(words)

    def spoken(token: Any) -> bool:
        return not any(start <= token.idx < stop for start, stop in quoted)

    acts = {verb.i: verb for verb in _acts_in(doc)}
    answered = False
    for sentence in doc.sents:
        named = _names_yes_and_no(sentence)
        answered = answered or named
        if named or not spoken(sentence.root):
            continue
        if any(spoken(token) and asks_openly(token) for token in sentence):
            return False
        asked = [verb for at, verb in acts.items() if sentence.start <= at < sentence.end and spoken(verb)]
        if any(not any(c.dep_ == "ccomp" and any(m.dep_ == "mark" and m.lower_ == "whether" for m in c.children)
                       for c in verb.children) for verb in asked):
            return False
        if asked:
            answered = True
        elif (of := _turned_round_for_a_yes_or_no(sentence)) is not None:
            if _the_addressee(of) or any(
                    t.pos_ == "CCONJ" and t.lower_ == "or"
                    # "Is there anything I should know?" asks for the thing.
                    or t.pos_ == "PRON" and t.tag_ == "NN" and any(c.dep_ == "relcl" for c in t.children)
                    for t in sentence):
                return False
            answered = True
    return answered


def _points_back(sentence: Any) -> bool:
    """Whether the sentence names what it is about with a word that points back: "play it", "open that"."""
    return any(t.pos_ == "PRON" and t.dep_ in ("dobj", "obj", "pobj", "nsubjpass")
               and (_person(t) == "3" or t.morph.get("PronType") == ["Dem"]) for t in sentence)


#: The tenses a finite statement's verb carries: present (third person and not), and past.
_TENSED = ("VBZ", "VBP", "VBD")


def _a_question(sentence: Any) -> bool:
    """Put to her as a question: it ends in a question mark, opens with a wh-word, or puts its helper before its
    subject ("can you", "is it")."""
    if sentence.text.rstrip().endswith("?"):
        return True
    return _interrogative(sentence, sentence.root)


def _only_talk(sentence: Any) -> bool:
    """A statement about someone's doing that does not put an act to her: it has a subject of its own, is not a
    question, and is not a request made in the speaker's or her name ("I want you to", "you should")."""
    if _a_question(sentence):
        return False
    root = sentence.root
    if _subject(root) is None:
        return False  # an imperative, a fragment, or a command the parse could not place: not ruled out
    # A statement is finite: its verb is tensed, or carries a tensed or modal helper. "Finder ... create a folder"
    # is not; it is "first open Finder, then create a folder" read wrongly, and a command.
    helpers = [c for c in root.children if c.dep_ in ("aux", "auxpass")]
    if root.tag_ not in _TENSED and not any(h.tag_ in (*_TENSED, "MD") for h in helpers):
        return False
    for verb in sentence:
        # A command inside the sentence ("keep playing 2048, I want to see a 1024 tile"), unless it is a clause
        # that hangs off another as its time or condition ("until you get", "when you are done").
        if (verb is not root and verb.pos_ in ("VERB", "AUX") and verb.tag_ == "VB" and _subject(verb) is None
                and verb.dep_ in ("advcl", "ccomp", "parataxis", "dep", "conj")
                and not any(c.dep_ == "mark" or (c.dep_ == "aux" and c.tag_ != "VB") for c in verb.children)):
            return False
    verbs = [root, *[c for c in root.children if c.dep_ == "conj" and c.pos_ in ("VERB", "AUX")]]
    return not any(_asks_her(verb) for verb in verbs)


def the_sentences_that_ask_her(text: str) -> list[str] | None:
    """The sentences of ``text`` that put something to her, each with the sentence before it when it points back to
    what that one named; [] when every sentence is only talk; None when it cannot be read.

    Only talk is a statement about someone's doing that asks her nothing: "I played chess last night", "I bet I could
    beat you", "you were good at 2048", "I think you got 2048 in 968 moves". A game or an app named there is what is
    being talked about. Questions, requests, commands and fragments are kept, and what they are for is read from them
    as it was before; a command the parse cannot place has no subject, so it is kept too."""
    words = str(text or "").strip()
    if not words:
        return []
    doc = _parse(words)
    if doc is None:
        return None
    sentences = list(doc.sents)
    kept: list[int] = []
    for index, sentence in enumerate(sentences):
        if _only_talk(sentence):
            continue
        if index > 0 and _points_back(sentence) and index - 1 not in kept:
            kept.append(index - 1)
        kept.append(index)
    return [sentences[i].text.strip() for i in sorted(set(kept))]
