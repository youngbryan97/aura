"""The chance of what a coin or a die shows: "You flip a fair coin three times. What is the probability of getting heads every time?".

What is thrown has faces that are all as likely, so each throw is a draw of one face that is put back. How many faces there are is told, or is
what such a thing has. What numbers a die is hoped to show is read as any other description of numbers is."""
from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from core.reasoning.counting_samples import probability_of_sample

__all__ = ["chance_of_a_throw", "faces_that_fit"]

_TIMES = {"once": 1, "twice": 2, "thrice": 3}


def _number(word: Any) -> int | None:
    from core.utils.english_cardinals import read_spoken_integer

    return int(word.text) if word.text.isdigit() else _TIMES.get(word.lower_) or read_spoken_integer(word.lower_)


@functools.lru_cache(maxsize=256)
def faces_that_fit(said: str, faces: int) -> int | None:
    """How many of the numbers from 1 to ``faces`` are what ``said`` says: "a number greater than 4", "an even number", "a multiple of 3"."""
    from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

    said = " ".join(said.split()).strip(" .?,")
    if (one := re.fullmatch(r"(?:an? |the (?:number|face) )?(\d+)", said)) is not None:
        return int(1 <= int(one[1]) <= faces)
    for asked in (f"How many whole numbers from 1 to {faces} are {re.sub(r'^(?:an?|any) (?:whole )?number (?:that is )?', '', said)}?",
                  f"How many {re.sub(r'^(?:an?|any) ', '', said)}s are there from 1 to {faces}?"):
        read = asked_in_numbers(words_of(asked), asked)
        came = come_to(read) if read is not None else None
        if came is not None and came[0].isdigit():
            return int(came[0])
    return None


def chance_of_a_throw(told: Sequence[Any], hope: Sequence[Any]) -> tuple[Fraction, int, int] | None:
    """The chance, how many throws it is of, and how many faces there are. ``hope`` are the words after what asks for the chance."""
    from core.language.what_a_word_names import one_of_them

    everything = [*told, *hope]
    thing = next((one for one in everything if one.pos_ in ("NOUN", "PROPN") and (one_of_them(one.lower_) or one.lemma_.lower()) in ("coin", "die", "dice")), None)
    if thing is None or any(one.lower_ in ("biased", "unfair", "loaded", "weighted", "given", "if", "until", "unless", "then", "first", "second", "third", "last") and not (one.lower_ == "if" and one.i < thing.i) for one in everything):
        return None
    coin = thing.lemma_.lower() == "coin"
    faces = 2 if coin else next((many for one in everything for part in [one.lower_.split("-")[0]] if "side" in one.lower_ or one.i + 2 < len(one.doc) and one.doc[one.i + 2].lower_.startswith("side")
                                 if (many := _spoken(part)) is not None), 6)
    if (many := _so_many_things(thing)) is None:
        return None
    times = [number for one in everything if one.lower_ in _TIMES for number in [_TIMES[one.lower_]]]
    times += [number for one in told if one.lemma_.lower() == "time" and one.pos_ == "NOUN" for each in one.children if (number := _number(each)) is not None]
    throws = many * (times[0] if len(times) == 1 else 1)
    if len(times) > 1 or not 1 <= throws <= 60:
        return None
    few = _those_singled_out(hope) if coin else 0
    if few:
        # "The penny and the dime come up the same": the other coins may fall as they like.
        if few > throws or not all(_is_told_of(name, told) for name in _singled_out(hope)):
            return None
        throws, hope = few, [one for one in hope if not any(one in name.subtree for name in _singled_out(hope))]
    chance = _of_coins(hope, throws, named=bool(few)) if coin else _of_dice(hope, throws, faces)
    return None if chance is None else (chance, throws, faces)


def _singled_out(hope: Sequence[Any]) -> list[Any]:
    """The things a hope names one by one: "the penny and the dime", "the red coin". "The coins" and "the three coins" are all of them."""
    subjects = [one for one in hope if one.dep_ in ("nsubj", "nsubjpass") and one.pos_ in ("NOUN", "PROPN") and one.tag_ not in ("NNS", "NNPS")]
    names = [name for one in subjects for name in (one, *one.conjuncts)]
    return names if len(names) > 1 or any(child.dep_ in ("amod", "compound") for name in names for child in name.children) else []


def _those_singled_out(hope: Sequence[Any]) -> int:
    return len(_singled_out(hope))


def _is_told_of(name: Any, told: Sequence[Any]) -> bool:
    """Whether the coin a hope names is one of those the text names: by its own word, or by the word that tells it from the others."""
    said = {one.lemma_.lower() for one in told}
    marks = [child.lemma_.lower() for child in name.children if child.dep_ in ("amod", "compound")] or [name.lemma_.lower()]
    return all(mark in said for mark in marks)


def _so_many_things(thing: Any) -> int | None:
    """How many are thrown at once: "three standard, six-faced dice", "a pair of dice", "a coin". None where the text does not say."""
    doc = thing.doc
    before = [one for one in thing.subtree if one.i < thing.i]
    of_faces = {one.i for one in before if one.i + 2 < len(doc) and doc[one.i + 1].text == "-" and doc[one.i + 2].lower_.startswith(("side", "face"))}
    told = {number for one in before if one.i not in of_faces and (number := _number(one)) is not None}
    if told:
        return told.pop() if len(told) == 1 else None
    if thing.dep_ == "pobj":
        held_in = thing.head.head
        if thing.head.lower_ == "of" and held_in.pos_ == "NOUN":
            return 2 if held_in.lower_ == "pair" else None
    return 1 if thing.lower_ in ("coin", "die") or any(one.lower_ in ("a", "an") for one in before) else None


def _spoken(said: str) -> int | None:
    from core.utils.english_cardinals import read_spoken_integer

    return int(said) if said.isdigit() else read_spoken_integer(said)


def _of_coins(hope: Sequence[Any], throws: int, *, named: bool = False) -> Fraction | None:
    lows = [one.lower_ for one in hope]
    sides = [one for one in lows if one.rstrip("s") in ("head", "tail")]
    if "same" in lows:
        return Fraction(2, 2 ** throws) if all(one.lower_ in ("coin", "coins", "side", "sides", "face", "faces", "way", "time", "times", "probability", "chance", "result")
                                               for one in hope if one.pos_ in ("NOUN", "PROPN")) else None
    if len(sides) != 1 or any(one.pos_ in ("NOUN", "PROPN", "ADJ") and one.lower_ not in (*sides, "time", "times", "flip", "flips", "toss", "tosses", "coin", "coins", "least", "most", "more", "fewer", "less", "all", "both", "every", "exactly")
                              for one in hope):
        return None
    # What is said of coins named one by one is said of each of them, where no number is given.
    if (bounds := _so_many(hope, throws) or ((throws, throws) if named and not any(_number(one) for one in hope) else None)) is None:
        return None
    return Fraction(probability_of_sample((1, 1), (bounds, (0, throws)), throws, replacement=True)[0])


def _so_many(hope: Sequence[Any], throws: int) -> tuple[int, int] | None:
    """How many of the throws are to come out so: "every time", "at least one", "exactly two", "no"."""
    lows = [one.lower_ for one in hope]
    if {"no", "neither", "none", "not", "never"} & set(lows):
        return 0, 0
    many = next((number for one in hope if one.lower_ not in _TIMES and one.i and not one.nbor(-1).lower_ == "every" and (number := _number(one)) is not None), None)
    if {"every", "all", "both", "each"} & set(lows) and many is None:
        return throws, throws
    if many is None:
        return (1, 1) if throws == 1 else None
    text = " ".join(lows)
    if re.search(r"\bat least\b", text):
        return many, throws
    if re.search(r"\bat most\b", text):
        return 0, many
    if re.search(r"\bmore than\b", text):
        return many + 1, throws
    if re.search(r"\b(?:fewer|less) than\b", text):
        return 0, many - 1
    return many, many


def _of_dice(hope: Sequence[Any], throws: int, faces: int) -> Fraction | None:
    if (bound := _total_predicate(hope)) is not None:
        from core.cognition.polynomial_projections import independent_totals
        from core.cognition.what_a_phrase_comes_to import selected_numbers
        from core.cognition.words_of_numbers import Word

        if not 1 <= faces <= 20 or (counts := independent_totals(tuple(range(1, faces + 1)), throws)) is None:
            return None
        predicate = [Word(w.text, w.lemma_.lower(), w.tag_) for w in bound]
        selected = selected_numbers(predicate, tuple(counts))
        return Fraction(sum(counts[n] for n in selected), sum(counts.values())) if selected is not None else None
    if throws != 1:
        return None
    begins = next((at for at, one in enumerate(hope) if one.lower_ in ("getting", "rolling", "throwing", "shows", "show", "is", "get", "roll", "obtaining")), None)
    many = faces_that_fit(" ".join(one.text for one in hope[(begins if begins is not None else -1) + 1:]), faces)
    return None if many is None else Fraction(many, faces)


def _total_predicate(words: Sequence[Any]) -> Sequence[Any] | None:
    """Find a clause whose subject denotes the sum of the throws."""
    from core.cognition.words_of_numbers import operation_named

    at = 1 if words and words[0].lower_ in ("that", "of") else 0
    at += int(at < len(words) and words[at].tag_ in ("DT", "PRP$"))
    if at >= len(words) or not (operation_named(words[at].lemma_.lower()) == "sum" or words[at].lemma_.lower() == "total"):
        return None
    at += 1
    if at < len(words) and words[at].lower_ == "of":
        at += 1
        while at < len(words) and (words[at].tag_ in ("DT", "PDT", "PRP$") or words[at].lower_ in ("both", "all")):
            at += 1
        if at >= len(words) or words[at].lemma_.lower() not in ("die", "dice", "throw", "roll"):
            return None
        at += 1
    return words[at:] or None
