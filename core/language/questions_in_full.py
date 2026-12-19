"""A question that points back, put in full from the request it is in: "look at my screen and tell me what is on it" asks what
is on my screen, and "look up Ada Lovelace and tell me when she was born" asks when Ada Lovelace was born.

Each part of a request is read by itself when its steps are worked out, and a question that says "it" cannot be: on 19
December 2026 "what is on it" was given to the ability that inspects her own services, which was sure of it.

What the word stands for is read by grammar alone: the one thing named in the clause before. Where that clause names two, or
what it names is one and the word is for several, nothing here can tell, so the word is left as it was said and
``points_back`` still finds it there.

Only questions are put in full. In an act, "it" is as often what the step before gives ("fetch the page and read it out") as
what was named.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

__all__ = ["hangs_as_a_question", "in_full", "joined_questions", "opens_by_asking", "points_back", "the_question_in", "what_follows",
           "whoever_it_was"]

#: The grammar's tags for the words a question opens with.
_ASKING_WORDS = frozenset({"WP", "WP$", "WDT", "WRB"})
#: The places in a clause where a thing is named.
_NAMED_IN = frozenset({"nsubj", "nsubjpass", "dobj", "obj", "attr", "pobj", "dative"})


def opens_by_asking(word: Any) -> bool:
    return word.tag_ in _ASKING_WORDS


def hangs_as_a_question(clause: Any) -> bool:
    """Whether a clause is the question an act hands on: "what time it is" in "tell me what time it is". After an act still to be
    done, a clause of the past is one too, though the grammar reads it as saying when: nothing can be told "when she was
    born", and it can be told "when the kettle boils"."""
    if not opens_by_asking(clause.left_edge):
        return False
    if clause.dep_ == "ccomp":
        return True
    return clause.dep_ == "advcl" and clause.head.tag_ == "VB" and any(
        "Past" in one.morph.get("Tense") and "Fin" in one.morph.get("VerbForm") for one in (clause, *clause.children))


def _question_of(word: Any) -> Any | None:
    """The question ``word`` is in, by the verb it rests on: one put to her, one an act hands on, or one joined to either."""
    for above in word.ancestors:
        if above.pos_ in ("VERB", "AUX"):
            asks = opens_by_asking(above.left_edge) and above.dep_ in ("ROOT", "conj") or hangs_as_a_question(above)
            return above if asks else None
    return None


def _is_a_place(word: Any) -> bool:
    """"There", where it is somewhere: "how many people live there". The one in "how many are there" is another word to her grammar."""
    return word.pos_ == "ADV" and word.lemma_.casefold() == "there" and word.dep_ == "advmod" and word.head.pos_ in ("VERB", "AUX")


def _pointing_back(read: Any) -> list[tuple[Any, Any]]:
    """Each word for a third person, thing or place that a question has, and the question."""
    asked = ((word, _question_of(word)) for word in read if _is_a_place(word)
             or word.pos_ == "PRON" and "3" in word.morph.get("Person") and "Prs" in word.morph.get("PronType"))
    return [(word, question) for word, question in asked if question is not None]


def _may_stand_for_nothing(word: Any) -> bool:
    """"It" as a subject may: "what time it is". Grammar does not tell that from "how long it is"."""
    return (word.dep_ in ("nsubj", "nsubjpass") and word.tag_ == "PRP" and "Neut" in word.morph.get("Gender"))


def _what_it_stands_for(word: Any, question: Any) -> tuple[int, int, bool] | None:
    """Where the one thing ``word`` stands for is named, and whether it is several; None where that is not settled."""
    read, starts = question.doc, question.left_edge.i

    def named(places: frozenset[str], sorts: tuple[str, ...]) -> list[Any]:
        return [one for one in read[:starts] if one.pos_ in sorts and one.dep_ in places
                and not any(above.pos_ in ("NOUN", "PROPN") and above.i < starts for above in one.ancestors)]

    def clause_of(one: Any) -> int:
        return next((above.i for above in one.ancestors if above.pos_ in ("VERB", "AUX")), -1)

    # A name is no time to do a thing by, though the grammar can read one so: "Look up Ada Lovelace."
    things = named(_NAMED_IN, ("NOUN", "PROPN")) or named(frozenset({"npadvmod"}), ("PROPN",))
    here = [one for one in things if clause_of(one) == clause_of(things[-1])]
    if len(here) != 1:
        return None
    thing, = here
    # Who did it is named there too, though not told: "who painted it and when he died". "Who was she" names one person.
    # A title can hold an act of its own below that one: "who wrote Gone with the Wind".
    for does in (above for above in thing.ancestors if above.pos_ in ("VERB", "AUX") and above.lemma_ != "be"):
        if any(one.tag_ == "WP" and one.dep_ in _NAMED_IN for one in does.children):
            return None
    joined = any(one.dep_ == "conj" for one in thing.children)
    many = joined or "Plur" in thing.morph.get("Number")
    several = "Plur" in word.morph.get("Number")
    # A name of one thing can end as a plural does: "Leeds".
    if not _is_a_place(word) and (several and not many or many and not several and (joined or thing.pos_ != "PROPN")):
        return None
    inside = [one for one in thing.subtree if one.i < starts]
    while inside[-1].dep_ in ("cc", "punct"):
        inside.pop()
    # What is only asked there is not named: "search for who invented it, then look up where he lived".
    if any(opens_by_asking(one) for one in inside):
        return None
    return inside[0].idx, inside[-1].idx + len(inside[-1].text), many


def _asks_who(word: Any) -> bool:
    """Whether ``word`` asks for somebody not named there. "Who was the architect of it" names them, though not by name."""
    does = next((above for above in word.ancestors if above.pos_ in ("VERB", "AUX")), None)
    return word.tag_ == "WP" and word.lemma_.casefold() in ("who", "whom") and does is not None and does.lemma_ != "be"


def whoever_it_was(said: str) -> list[tuple[int, int, bool]]:
    """Where a question in ``said`` has a word for whoever the question before it asks after, and whether the word says
    whose: "he", in "who painted Guernica and when he died"."""
    from core.language.english_grammar import parse

    read = parse(str(said or ""))
    if read is None:
        return []
    return [(word.idx, word.idx + len(word.text), word.tag_ == "PRP$") for word, question in _pointing_back(read)
            if "Neut" not in word.morph.get("Gender") and _what_it_stands_for(word, question) is None
            and any(_asks_who(one) for one in read[:question.left_edge.i])]


def joined_questions(said: str) -> list[tuple[int, int]]:
    """Where a question handed on by an act ends and another joined to it begins: "find out who painted it and when he died"
    asks two things."""
    from core.language.english_grammar import parse

    read = parse(str(said or ""))
    found = []
    for word in read if read is not None else ():
        # By the "and" before it: without a full stop after it her grammar hangs the second question on the act.
        start = word.left_edge.i
        if (word.pos_ in ("VERB", "AUX") and opens_by_asking(word.left_edge) and start and read[start - 1].pos_ == "CCONJ"
                and any(one.pos_ in ("VERB", "AUX") and hangs_as_a_question(one) for one in read[:start])):
            before = start - 1
            while before > 0 and read[before].pos_ in ("CCONJ", "PUNCT"):
                before -= 1
            found.append((read[before].idx + len(read[before].text), read[start].idx))
    return found


def the_question_in(said: str) -> tuple[int, int, bool] | None:
    """Where the one question ``said`` asks is, without an act that only hands it on, and whether it is about her or whoever asks
    it. None where it asks none, or more than one."""
    from core.language.english_grammar import parse

    read = parse(str(said or ""))
    asks = [] if read is None else [word for word in read if word.pos_ in ("VERB", "AUX") and (
        opens_by_asking(word.left_edge) and word.dep_ == "ROOT" or hangs_as_a_question(word))]
    if len(asks) != 1:
        return None
    # In order: what a preposition left at the end goes with stands first ("which country he came from").
    inside = sorted(asks[0].subtree, key=lambda word: word.i)
    while inside[-1].is_punct or inside[-1].is_space:
        inside.pop()
    ours = any({"1", "2"} & set(word.morph.get("Person")) for word in inside if word.pos_ == "PRON")
    return inside[0].idx, inside[-1].idx + len(inside[-1].text), ours


def what_follows(said: str, acts: Collection[tuple[str, str]]) -> tuple[int, int] | None:
    """Where what is said to one of ``acts``, each a verb and its particle, is: "Mary Anning" in "look up Mary Anning". The
    grammar can read that particle as a preposition before a name, so it goes by the act and its place. None for another act."""
    from core.language.english_grammar import parse

    read = parse(str(said or ""))
    if read is None:
        return None
    for act in read:
        rest = [word for word in read[act.i + 2:] if not word.is_space]
        while rest and rest[-1].is_punct:
            rest.pop()
        if act.tag_ == "VB" and rest and (act.lemma_.casefold(), read[act.i + 1].text.casefold()) in acts:
            return rest[0].idx, rest[-1].idx + len(rest[-1].text)
    return None


def points_back(said: str) -> list[tuple[int, int, bool]]:
    """Where a question in ``said`` has a word for something named elsewhere, and whether that word may stand for nothing."""
    from core.language.english_grammar import parse

    read = parse(str(said or ""))
    return [] if read is None else [(word.idx, word.idx + len(word.text), _may_stand_for_nothing(word)) for word, _question in _pointing_back(read)]


def in_full(said: str, *, stands_for_something_in: Sequence[tuple[int, int]] = ()) -> str:
    """``said`` with what its questions point back to named in them, where that is settled. A word that may stand for nothing is
    put in full only in the stretches of ``said`` given."""
    from core.language.english_grammar import parse

    # From the last to the first, so what is still to be read stays where it was.
    text = str(said or "")
    ahead = len(text)
    while (read := parse(text)) is not None:
        here = [(word, question) for word, question in _pointing_back(read) if word.idx < ahead and (
            not _may_stand_for_nothing(word) or any(start <= word.idx < end for start, end in stands_for_something_in))]
        if not here:
            break
        word, question = here[-1]
        ahead = word.idx
        stands_for = _what_it_stands_for(word, question)
        if stands_for is None:
            continue
        start, end, many = stands_for
        named = text[start:end]
        if word.tag_ == "PRP$":
            named += "'" if many and named.endswith("s") else "'s"
        elif _is_a_place(word):
            named = f"in {named}"
        text = text[:ahead] + named + text[ahead + len(word.text):]
    return text
