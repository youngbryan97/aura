"""Whether a source says what a claim says, however its sentence is put.

"The Titanic sank in 1912" and "On April 15, 1912, after striking an iceberg, Titanic broke apart and sank" say one thing of
the ship. Her checker read only the claim's own sentence, word for word or with a phrase moved, so on 20 December 2026 none of
60 claims looked up through her own search, 30 of them true, was settled by any of the 416 pages it found.

Her grammar gives the parts of a claim: the act, whom and what it joins, and each particular it gives (when, where, how much).
A source says it where one sentence, in its own voice, has the same act between the same things and gives every one of those
particulars. Nothing is weighed and nothing is near enough: a part that is missing, or other, leaves the claim open.

A source says otherwise in four ways, each shown by its own sentences:
- it denies it: the same statement with "not";
- it dates the act, always to one year, and that is another year. A page that dates it twice speaks of something that happens
  more than once, and settles nothing;
- it names the one holder of a role ("the capital of Australia") and that is somebody or something else;
- it gives the same measure of the thing ("metres tall"), and that is another figure when rounded as the claim rounds it.
Another place, another maker or another prize is no contradiction: a thing can have two.

What it does on pages of her own search, by sources whose standing counts. On the 30 claims it was built on, 8 of 15 true ones
are borne out by one source and 4 by two, and 1 of 15 false ones is refuted by two. On 30 it was not, scored once: 4 of 15 by
one and none by two, and no false one is refuted. No false claim was borne out in either, and no true one refuted. It misses a
subject called "it" or "she", another verb for the same act ("empties into", "born near") and any fact spread over two
sentences.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Literal

from core.epistemics.what_a_sentence_says import (
    IN_A_PLACE,
    NARROWS,
    Said,
    acts_in,
    by_whom_in,
    child_of,
    dated,
    how_many,
    hung_on,
    is_a_kind,
    is_past,
    measured,
    named_acts_in,
    named_in_full,
    names_the_one,
    narrowing,
    on_a_condition,
    particulars,
    stem_of,
    the_first_to,
    ways_written,
    what_is_claimed,
    what_it_is,
    with_its_particle,
    year_of,
)

__all__ = ["what_a_source_says_of_it"]

#: The prepositions that say a thing was at a time; "by", "before", "since" and "near" say something else.
_AT_A_TIME = frozenset({"in", "on", "at", "during"})


def _covers(wanted: list[Any], there: list[Any]) -> bool:
    return all(any(ways_written(word) & ways_written(other) for other in there) for word in wanted)


@dataclass(slots=True)
class _Page:
    """What a source calls the things a claim names."""

    text: str
    known: dict[tuple[str, ...], bool] = field(default_factory=dict)

    def is_short_for(self, short: str, full: list[Any]) -> bool:
        """Whether the last word of a name, alone, can only be that name here: the page writes it in full and gives the word to
        nobody and nothing else."""
        words = tuple(word.text for word in full)
        if words not in self.known:
            before = re.findall(rf"\b([A-Z][\w'’-]*)\s+{re.escape(words[-1])}\b", self.text)
            whole = re.search(rf"\b{re.escape(' '.join(words))}\b", self.text) is not None
            others = {word for word in before if word not in words and word.lower() not in {"the", "a", "an"}}
            self.known[words] = whole and not others
        return short == words[-1] and self.known[words]


def _is_the_same(wanted: Any, there: Any, page: _Page) -> bool:
    """Whether two nouns, with what narrows them, name one thing. "No" before one is left to whoever asks."""
    if wanted is None or there is None or not ways_written(wanted) & ways_written(there) or how_many(there) not in ("none", how_many(wanted)):
        return False
    full, other = named_in_full(wanted), named_in_full(there)
    if wanted.pos_ == "PROPN":
        if len(other) == 1 and len(full) > 1:
            return page.is_short_for(there.text, full)
        # What is said beside a name narrows nothing ("Irish author Bram Stoker", "Sir Alexander Fleming"); another name in it
        # makes it another's.
        return _covers(full, other) and _covers([word for word in other if word.pos_ == "PROPN" and not _styles(word, there)], full)
    return _covers(full, other) and _covers(other, full) and _hung_on(wanted, there, page)


def _styles(word: Any, name: Any) -> bool:
    """Whether a word before a name says what its holder is: "Sir", "President", "Queen"."""
    from core.language.what_a_word_names import first_sense_is_a

    return word.i < name.i and word.dep_ in NARROWS and first_sense_is_a(word.text, "person") is True


def _is_of_the_kind(wanted: Any, there: Any, page: _Page) -> bool:
    """Whether what is said to be the one noun is said to be the other: "flightless birds" are birds, "the federal capital of
    Australia" is the capital of Australia, and neither "a former capital" nor "the education capital" is."""
    from core.language.what_a_word_names import first_sense_is_a, leaves_it_the_kind_it_was

    if not ways_written(wanted) & ways_written(there) or not _covers(named_in_full(wanted), named_in_full(there)) or not _hung_on(wanted, there, page):
        return False
    for word in narrowing(there):
        if _covers([word], named_in_full(wanted)) or word.dep_ == "poss":
            continue
        # Her grammar takes an adjective it has not met ("flightless") for a noun.
        if word.dep_ in ("amod", "compound", "nmod") and child_of(word, "neg", "advmod") is None and any(
                leaves_it_the_kind_it_was(written) for written in _written(word)):
            continue
        if word.dep_ == "compound" and first_sense_is_a(f"{word.text}_{there.lemma_}", wanted.lemma_) is True:
            continue
        return False
    return True


def _written(word: Any) -> tuple[str, ...]:
    """A word as WordNet may have it; one her grammar cut at its hyphens ("semi-aquatic") is put together again, with the hyphen
    and without."""
    first = last = word.i
    while first >= 2 and word.doc[first - 1].text == "-" and not word.doc[first - 2].whitespace_:
        first -= 2
    while last + 2 < len(word.doc) and word.doc[last + 1].text == "-" and not word.doc[last].whitespace_:
        last += 2
    if first == last:
        return (word.lemma_,)
    whole = word.doc[first:last + 1].text.lower()
    return whole, whole.replace("-", "")


def _hung_on(wanted: Any, there: Any, page: _Page) -> bool:
    """Whether everything hung on the one noun is hung on the other."""
    others = hung_on(there)
    return all(any(how == other_how and _is_the_same(thing, other, page) for other_how, other in others)
               for how, thing in hung_on(wanted))


def _gives(wanted: tuple[str, Any], there: list[tuple[str, Any]], page: _Page) -> bool:
    how, thing = wanted
    there = [(other_how, other) for other_how, other in there if how_many(other) != "none"]
    when = dated(thing)
    if when and how in _AT_A_TIME:
        return any(other_how in _AT_A_TIME and when <= dated(other) for other_how, other in there)
    return any(how == other_how and _is_the_same(thing, other, page) for other_how, other in there)


def _in_a_story(said: Said, wanted: list[tuple[str, Any]], page: _Page) -> bool:
    """Whether what is said holds only in something made up or thought: "in the novel, the Titanic sank"."""
    from core.language.what_a_word_names import first_sense_is_a

    def made_up(noun: Any) -> bool:
        return any(first_sense_is_a(noun.lemma_, kind) is True for kind in ("communication", "cognition")) or all(
            first_sense_is_a(noun.lemma_, kind) is True for kind in ("creation", "artifact"))

    return any(how in IN_A_PLACE and thing.pos_ == "NOUN" and made_up(thing) and not _gives((how, thing), wanted, page)
               for how, thing in particulars(said))


def _one_unit(unit: Any, other: Any) -> bool:
    from core.language.what_a_word_names import name_one_thing

    qualifiers = [word for word in narrowing(unit) if word.dep_ != "nummod"]
    other_qualifiers = [word for word in narrowing(other) if word.dep_ != "nummod"]
    return (
        (bool(ways_written(unit) & ways_written(other)) or name_one_thing(unit.lemma_, other.lemma_))
        and _covers(qualifiers, other_qualifiers) and _covers(other_qualifiers, qualifiers)
    )


def what_a_source_says_of_it(claim: str, text: str) -> tuple[Literal["holds", "refuted"] | None, str]:
    """What ``text`` says of ``claim``, with the sentence that says it."""
    from core.epistemics.checked_answer import published_assertions

    said = what_is_claimed(claim)
    if said is None:
        return None, ""
    page = _Page(text)
    subject = said.of if said.of is not None else said.to
    wanted = particulars(said)
    holds = denied = ""
    years: dict[str | None, str] = {}
    holders: dict[bool, str] = {}
    figures: dict[Fraction, str] = {}
    claimed_figure = measured(said.act) if said.kind == "measures" else None
    coarser_compatible = False
    # A role is looked for by its own word: what holds it may be somebody the claim does not name.
    about = said.act if said.kind == "is" else subject
    for sentence, published in published_assertions(text, containing=stem_of(about), past_asides=True):
        if said.kind == "does":
            verb = with_its_particle(said.act)
            there = [one for one in (*acts_in(sentence), *the_first_to(sentence)) if with_its_particle(one.act) == verb]
            there.extend(named_acts_in(sentence, verb) if said.to is None else by_whom_in(sentence, verb))
        else:
            there = [one for one in what_it_is(sentence) if one.kind == said.kind]
        for one in there:
            if (past := is_past(one)) is not None and past != is_past(said) or _in_a_story(one, wanted, page):
                continue
            # What is said of a kind of thing may hold only where, when or if; of one thing, saying where takes nothing away.
            given = particulars(one) + ([part for part in hung_on(one.act) if part[0] != "of"] if said.kind == "is" else [])
            if one.of is not None and is_a_kind(said.of or said.to) and (
                    on_a_condition(one) or not all(_gives(part, wanted, page) for part in given)):
                continue
            none = [noun for noun in (one.of, one.to, one.act) if noun is not None and how_many(noun) == "none"]
            if none and (one.denied or len(none) > 1):
                continue
            one = replace(one, denied=one.denied or bool(none))
            if said.kind == "measures":
                if not ways_written(said.act) & ways_written(one.act) or not _is_the_same(said.of, one.of, page):
                    continue
                mine, theirs = claimed_figure, measured(one.act)
                if mine is None or theirs is None or not _one_unit(mine[2], theirs[2]):
                    continue
                if one.denied:
                    if mine[0] == theirs[0] and mine[1] >= theirs[1]:
                        denied = denied or published
                    continue
                if theirs[1] < mine[1] and round(mine[0], theirs[1]) == theirs[0]:
                    # A coarser reading may include the claim without settling it.
                    coarser_compatible = True
                    continue
                figures.setdefault(round(theirs[0], mine[1]), published)
                continue
            if said.kind == "is":
                if not _is_of_the_kind(said.act, one.act, page):
                    continue
                same = _is_the_same(said.of, one.of, page)
                if same and one.denied:
                    denied = denied or published
                elif same:
                    holds = holds or published
                elif (names_the_one(said.act) and names_the_one(one.act) and not one.denied and said.of.pos_ == one.of.pos_ == "PROPN"
                      and _is_the_same(said.act, one.act, page)):
                    holders.setdefault(False, published)
                continue
            if (said.of is None) != (one.of is None) or (said.to is None) != (one.to is None):
                continue
            if said.of is not None and not _is_the_same(said.of, one.of, page) or said.to is not None and not _is_the_same(said.to, one.to, page):
                continue
            # Where a thing stands is where what happens to it happens.
            given += [(how, thing) for how, thing in hung_on(one.of if one.of is not None else one.to) if how != "of"]
            open_ = [part for part in wanted if not _gives(part, given, page)]
            if not open_ and one.denied:
                denied = denied or published
            elif not open_:
                holds = holds or published
            if not one.denied:
                for how, thing in given:
                    if how in _AT_A_TIME and (year := year_of(dated(thing))) is not None:
                        years.setdefault(year, published)
    year = next((found for how, thing in wanted if how in _AT_A_TIME and (found := year_of(dated(thing))) is not None), None)
    if claimed_figure is not None:
        if len(figures) > 1 or denied and claimed_figure[0] in figures:
            return None, ""
        if figures:
            figure, published = next(iter(figures.items()))
            if claimed_figure[0] == figure:
                return "holds", published
            if coarser_compatible and not denied:
                return None, ""
            return "refuted", denied or published
        return ("refuted", denied) if denied else (None, "")
    if holds:
        return (None, "") if denied else ("holds", holds)
    against = denied or holders.get(False, "")
    if not against and year is not None and len(years) == 1 and year not in years:
        against = next(iter(years.values()))
    return ("refuted", against) if against else (None, "")
