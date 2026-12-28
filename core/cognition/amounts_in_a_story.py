"""Amounts told in a story, and what is asked of them: "Mia has three times as many shells as Theo. Together they have 16. How many has Mia?".

Every clause is read by its grammar: whose amount it tells, of what, and what it is said to be, which may be a number, so many more than
another amount or so many times it. Each becomes one equation between amounts, and what is asked is answered only where the equations leave
it one value. What a verb does to what somebody has (sells it, finds it) is WordNet's to say. A clause with a number in it that is not
read to the end leaves the whole question alone, and so does a value that cannot be, such as half a shell.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sympy as sp

from core.cognition.amounts_as_said import (
    _MANY,
    _another,
    _by_the_verb,
    _deed,
    _verbed,
    _what_is_told,
)
from core.cognition.sentences_about_amounts import (
    _SMALL,
    _WHOLE,
    _at_another_time,
    _Clause,
    _clauses,
    _figure,
    _group,
    _in_place,
    _name,
    _NotReadError,
    _one_quality,
    _places,
    _Story,
    _times_in,
    _whose,
)
from core.cognition.so_much_for_each import is_a_stretch, time_it_takes
from core.cognition.what_is_told_of_amounts import _tell

__all__ = ["Told", "asked_of_amounts"]


@dataclass(frozen=True, slots=True)
class Told:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def _filled(what: str, whose: str, story: _Story) -> sp.Expr | None:
    """How many of what holds so many each come of what somebody has: 54 muffins in boxes of 6."""
    of = [(held, many) for (holds, held), many in story.each.items() if holds == what]
    if len(of) != 1 or any(key[1] == what for key in story.amounts) or story._known(whose, of[0][0]) is None:
        return None
    return story.has(whose, of[0][0]) / of[0][1]


def _by_what_goes_with_each(what: str, whose: str, story: _Story) -> sp.Expr | None:
    """So much for each, as many times as there are of them."""
    parts = []
    for (of, each_has), rate in story.each.items():
        if each_has != what:
            continue
        many = [key for key in story.amounts if key[1].split("|")[0] == of and (not whose or key[0] in (whose, ""))]
        # What somebody bought is what they paid for, whatever they had before.
        many = [key for key in many if "|" in key[1]] or many
        if len(many) != 1:
            return None
        parts.append(rate * story.amounts[many[0]])
    return sum(parts) if parts else None


#: What a question adds to say which of somebody's amounts it means.
_BY_NOW = frozenset({"left", "remain", "remaining", "now", "still"})
_AT_FIRST = frozenset({"first", "originally", "initially", "start", "begin", "beginning"})


def _asked(clause: _Clause, story: _Story) -> tuple[sp.Expr, str]:
    """The amount a question asks for, and what its answer is counted in."""
    words = [one for one in sorted((*clause.subject, clause.verb, *clause.after), key=lambda one: one.i) if not one.is_punct]
    if (takes := time_it_takes(words, _figure, story.each)) is not None:
        many, unit, what = takes
        story.units[f"{unit} it takes"] = f"{unit}s"
        came = sp.Rational(many) / story.each[unit, what]
        story.whole_numbers.append(came)
        return came, f"{unit} it takes"
    words, years = _at_another_time(_at_all_of_the_times(words, story))
    lows = [one.lower_ for one in words]
    if clause.verb.lemma_ == "cost":
        words = [one for one in words if one.lower_ not in ("would", "will")]  # "how much would 2 shirts cost?"
    could = [one for one in words if one.lower_ == "can"]
    if any(one.dep_ == "neg" or one.tag_ == "MD" and one not in could for one in words):
        raise _NotReadError("not asked of what is so")
    story.verb = clause.verb.lemma_.lower()
    if could:
        # "How many cartons can he fill?" has an answer where so many go in each. What else somebody could do is not told.
        words = [one for one in words if one not in could]
        came = _how_many(clause, words, 1, story) if lows[:2] == ["how", "many"] else (None, "")
        if came[0] is None or came[0] not in story.whole_numbers:
            raise _NotReadError("what could be")
        return came
    if (bill := _bill(words, story)) is not None:
        story.units["cost"] = "$"
        return bill, "cost"
    if "how" in lows and (at := lows.index("how") + 1) < len(lows):
        if words[at].lower_ in _MANY:
            return _how_many(clause, words, at, story)
        if words[at].pos_ in ("ADJ", "ADV"):
            by = words[at]
            name = _whose([one for one in clause.subject if one != by and one.lower_ != "how"], story)
            _nothing_over([one for one in words[at + 1:] if one not in clause.subject and one != clause.verb], story, name)
            if years and not _one_quality(by.lemma_.lower(), "age"):
                raise _NotReadError("what it will be by then")
            return story.of(name, by.lemma_.lower()) + years, by.lemma_.lower()
    if years:
        raise _NotReadError("what it will be by then")
    if lows[0] in ("what", "find") and story.verb in ("be", "find"):
        said = [one for one in words[1:] if one != clause.verb and one.pos_ not in ("DET", "AUX", "PART")]
        from core.cognition.words_of_numbers import kind_named

        if len(said) == 1 or len(said) == 3 and kind_named(said[0].lemma_) == "value" and said[1].lower_ == "of":
            if (named := story.read_formal_amount(said[-1])) is not None:
                return named, ""
        holders = [one for one in said if one.dep_ == "poss"]
        if holders and said[-1] not in holders:
            return story.of(_name([one for one in said if one.i <= holders[-1].i]), said[-1].lemma_.lower()), said[-1].lemma_.lower()
        if len(said) > 2 and said[1].lower_ == "of":
            return story.of(_name(said[2:]), said[0].lemma_.lower()), said[0].lemma_.lower()
        mine = [key for key in story.amounts if key[0] == _name(said)]
        if len(mine) == 1:
            return story.amounts[mine[0]], mine[0][1]
    raise _NotReadError(lows)


def _at_all_of_the_times(words: Sequence[Any], story: _Story) -> list[Any]:
    """A question without "in the two months" or "on Friday and Saturday", where those are all the times that were told of. Raise where they are others."""
    lows = [one.lower_ for one in words]
    if "than" in lows:
        return list(words)
    if asked := _times_in(words):
        if asked != story.times:
            raise _NotReadError(f"what it was in {sorted(asked)}")
        begins = next(at for at, one in enumerate(words) if one.lemma_.lower() in asked)
        ends = max(at for at, one in enumerate(words) if one.lemma_.lower() in asked)
        return [*words[:begins - (words[begins - 1].pos_ == "ADP")], *words[ends + 1:]]
    at = next((at for at, one in enumerate(words) if at > 1 and is_a_stretch(one.lemma_.lower()) and _figure(words[at - 1]) == len(story.times) > 1), None)
    if at is None:
        return list(words)
    begins = next((place for place in range(at, -1, -1) if words[place].pos_ == "ADP"), at - 1)
    return [*words[:begins], *words[at + 1:]]


def _bill(words: Sequence[Any], story: _Story) -> sp.Expr | None:
    """What so many of this and so many of that cost, where the price of one of each was told: "3 pens and 2 notebooks", "two adults and three children"."""
    lows = [one.lower_ for one in words]
    if story.verb not in ("cost", "pay", "spend", "be", "charge") or lows[:2] != ["how", "much"] and lows[:1] != ["what"]:
        return None
    begins = lows.index("for") + 1 if "for" in lows else next((at for at, one in enumerate(words) if _figure(one) is not None or at > 1 and one.lower_ in ("a", "an")), None)
    if begins is None:
        return None
    listed: list[list[Any]] = [[]]
    for one in words[begins:]:
        if one.lower_ == "and" or one.text == ",":
            listed.append([])
        elif one.lemma_.lower() != story.verb and one.lower_ not in _WHOLE and one.pos_ != "AUX" and one.lower_ != "in":
            listed[-1].append(one)
    whole = sp.Integer(0)
    for run in filter(None, listed):
        many = 1 if run[0].lower_ in ("a", "an") else _figure(run[0])
        kind = _name(run[1:])
        price = story.each.get((kind, "cost"), story.amounts.get((kind, "cost")))
        if many is None or price is None:
            return None
        whole += sp.Rational(many) * price
    return whole


def _nothing_over(rest: Sequence[Any], story: _Story, *used: str) -> None:
    """Raise where a question says more than was taken from it: "on Tuesday", "of the red ones"."""
    known = {word for one in used for word in one.split()}
    # "Over the weekend", "in all that time": all of it.
    if rest and rest[0].lower_ in ("over", "during", "throughout") and is_a_stretch(rest[-1].lemma_.lower()) and all(one.pos_ in ("ADP", "DET", "ADJ") for one in rest[:-1]):
        return
    for one in rest:
        if one.lower_ not in _SMALL | _WHOLE | _BY_NOW | _AT_FIRST and one.lemma_.lower() not in known and one.pos_ not in ("AUX", "PUNCT"):
            raise _NotReadError(one.text)


def _how_many(clause: _Clause, words: Sequence[Any], at: int, story: _Story) -> tuple[sp.Expr, str]:  # noqa: PLR0911
    """What "how many shells has Mia" asks for."""
    verb, lows = story.verb, [one.lower_ for one in words]
    start = at + 1
    more = words[start].lower_ if start < len(words) and words[start].lower_ in ("more", "fewer", "less") else ""
    counted: list[Any] = []
    for one in words[start + bool(more):]:
        # The words asked for stand together: "shells" and then, past "does", whose they are.
        if one.pos_ not in ("NOUN", "PROPN", "ADJ") or one == clause.verb or one.i - words[at].i != len(counted) + 1 + bool(more):
            break
        counted.append(one)
    what = _name(counted)
    if what == "money":
        what = ""
    of = what or _by_the_verb(verb) or ("money" if words[at].lower_ == "much" else _what_is_told(story))
    whose = [one for one in clause.subject if one not in counted and one.lower_ not in ("how", *_MANY, "there", more)]
    if what and what not in story.counted and not any(key[1].split("|")[0].endswith(f" {what}") or key[1] == what for key in (*story.amounts, *story.each)) and (whose or verb == "be"):
        raise _NotReadError(what)  # nothing told was counted in these
    who = [one.lower_ for one in whose]
    rest = [one for one in words[start + bool(more) + len(counted):] if one not in clause.subject and one != clause.verb]
    if (whose or verb in ("be", "leave", "remain", "stay")) and (where := _in_place(_places(rest)[1])) and story.where and story.where <= where:
        rest = _places(rest)[0]  # "in the box", which is where all of them were said to be
    if more and "than" in lows:
        than = next(at for at, one in enumerate(words) if one.lower_ == "than")
        whose = [one for one in whose if one.i < words[than].i]
        name, tagged = _whose(whose, story) if whose else "", _verbed(verb, of, story)
        _nothing_over([one for one in rest if one.i < words[than].i], story, name)
        gap = _known_of(name, tagged, story) - _another(words[than + 1:], of, story, name)
        return (gap if more == "more" else -gap), of
    if set(lows) & _AT_FIRST:
        name = _whose(whose, story)
        _nothing_over(rest, story, name)
        return story.of(name, of), of
    if set(lows) & _BY_NOW:
        name = _whose(whose, story) if whose else ""
        _nothing_over(rest, story, name)
        if (name, of) in story.unsettled:
            raise _NotReadError(of)
        kept = [key for key in story.now if key[1] == of and (not whose or key[0] == name)]
        if not whose and ("", of) in kept:
            kept = [("", of)]  # "how many are left on the table": the ones there, not the ones somebody took
        if len(kept) != 1:
            raise _NotReadError(lows)
        return story.now[kept[0]], of
    if [one.lower_ for one in rest] == ["between", "them"]:
        rest, lows = [], [*lows, "together"]  # "how many do they have between them"
    if set(lows) & _WHOLE or who == ["they"]:
        _nothing_over(rest, story)
        if not whose and (rated := _by_what_goes_with_each(of, "", story)) is not None:
            return rated, of
        tagged = _verbed(verb, of, story)
        name = "" if not whose or _group([one for one in whose if one.lower_ not in _WHOLE], story) else _whose(whose, story)
        if name:
            return _known_of(name, tagged, story), of
        group = _group([one for one in whose if one.lower_ not in _WHOLE], story) or [key[0] for key in story.amounts if key[1] == tagged]
        if not group:
            raise _NotReadError(lows)
        return sum(_known_of(one, tagged, story) for one in group), of
    if not whose and what:
        if verb == "be":
            _nothing_over(rest, story)
            rated = _by_what_goes_with_each(what, "", story)
            return (rated if rated is not None else _known_of("", what, story)), what
        return story.of("", " ".join([verb, *(one.lemma_.lower() for one in rest if one.lower_ not in _SMALL)])), what
    name = "each " + _name([one for one in whose if one.lower_ != "each"]) if "each" in who else _whose(whose, story)
    _nothing_over(rest, story, name)
    if (filled := _filled(of, name, story)) is not None:
        story.whole_numbers.append(filled)
        return filled, of
    if of == "money" and _deed(verb) < 0 and (gone := [key for key in story.amounts if key[0] == name and key[1].startswith("money|")]):
        # What was spent is not what is left.
        if len(gone) != 1:
            raise _NotReadError(gone)
        return story.amounts[gone[0]], of
    return _known_of(name, _verbed(verb, of, story), story), of


def _known_of(name: str, what: str, story: _Story) -> sp.Expr:
    """What somebody has of something, or what comes to it by how much goes with each of theirs or by the kinds of it: red balls and blue."""
    if story._known(name, what) is None and (name, what) not in story.now:
        if kinds := [key for key in story.amounts if key[0] == name and key[1].endswith(f" {what}")]:
            return sum(story.has(*key) for key in kinds)
        plain, _, verb = what.partition("|")
        if name.startswith("each ") and story._known(name, plain) is not None:
            return story.of(name, plain)
        for of in (plain, "cost" if verb in ("spend", "pay") or plain == "money" else ""):
            if of and (rated := _by_what_goes_with_each(of, name, story)) is not None:
                return rated
    return story.has(name, what)


def _put(value: sp.Expr, of: str, story: _Story, unit: str) -> str:
    of = of.split("|")[0]
    if not unit:
        unit = next((unit for what, unit in story.units.items() if what.split("|")[0] == of or _one_quality(what, of) or unit == "$" and {what.split("|")[0], of} <= {"money", "cost"}), "")
    number = str(value)
    if not value.is_Integer and (scaled := value * 10**4).is_Integer:
        whole, decimals = divmod(abs(int(scaled)), 10**4)
        number = f"{'-' if value.is_negative else ''}{whole}.{decimals:04d}".rstrip("0")
    if unit == "$":
        return f"${number}." if value.is_Integer else f"${float(value):.2f}."
    return f"{number} {unit}.".replace(" .", ".")


@functools.lru_cache(maxsize=8)
def asked_of_amounts(text: str) -> Told | None:
    """What a story's question of amounts comes to; None where a clause that tells of one was not read, or where it is left open."""
    from core.cognition.formal_quantities import in_numeric_prose
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if "?" not in text or len(text) > 2_000:
        return None
    projection = in_numeric_prose(text)
    if projection is None or (document := parse(projection.text)) is None:
        return None
    story, answers = _Story(), []
    names = {symbol for _, term in projection.expressions for symbol in term.free_symbols}
    names.update(*(relation.free_symbols for _, relation in projection.relations))
    coordinates = {symbol: sp.Dummy(symbol.name) for symbol in names}
    standalone = {position: relation for position, relation in projection.relations}
    for position, term in projection.expressions:
        story.formal_amounts[position] = term.xreplace(coordinates)
    facts = []
    local_equations = 0
    try:
        sentences = list(sentences_by_their_marks(document))
        for index, sentence in enumerate(sentences):
            span = projection.source_span(sentence.start_char, sentence.end_char)
            if span is None:
                return None
            if sentence.start_char in standalone:
                # Only the entire declarative sentence can assert a fact.
                # Embedded, quoted, conditional and questioned formulae
                # must not be promoted to independent equations.
                if answers or len(sentence) != 2 or sentence[-1].text != ".":
                    return None
                relation = standalone.pop(sentence.start_char)
                story.say(relation.lhs.xreplace(coordinates), relation.rhs.xreplace(coordinates))
                story.formal_rules.append(story.rules[-1])
                continue
            if not any(one.is_alpha for one in sentence):
                continue
            question = sentence.text.rstrip().endswith("?")
            if question and (standalone or (story.formal_rules and story.measures)):
                return None
            current = story.for_question() if question else story
            if story.measures and question:
                from core.cognition.operations_on_measurements import expression_asked

                measured = expression_asked(sentence, facts, current)
                if measured is not None:
                    if answers or index + 1 != len(sentences) or story.read_formal_amounts != story.formal_amounts.keys():
                        return None
                    value, unit = measured
                    answer = _put(value, "", current, unit)
                    return Told(((span, answer),),
                                "Each operand was bound to its stated measure. The equations establish the result in SI units.")
            for clause in _clauses(sentence):
                if not clause.asks:
                    _tell(clause, current)
                    continue
                wanted, of = _asked(clause, current)
                result = _worth(wanted, current)
                if result is None:
                    return None
                value, unit = result
                answers.append((span, _put(value, of, current, unit)))
            if question:
                # Only source coverage survives. Even a solved hypothetical
                # must never become evidence for a later answer.
                story.read_formal_amounts.update(current.read_formal_amounts)
                local_equations += len(current.rules) - len(story.rules)
            else:
                facts.append(sentence)
    except _NotReadError:
        return None
    if standalone or not answers or story.read_formal_amounts != story.formal_amounts.keys():
        return None
    equations = len(story.rules) + local_equations
    return Told(tuple(answers), f"Every amount told was written as an equation, {equations} in all, and they leave this one value.")


def _worth(wanted: sp.Expr, story: _Story) -> tuple[sp.Expr, str] | None:
    """The one value the equations leave an amount; None where they leave it open, contradict each other or make a count that cannot be."""
    letters = list(story.amounts.values())
    target, rules, unit = story.in_common_units(wanted)
    if story.formal_amounts or story.formal_rules:
        mentioned = set().union(target.free_symbols, *(rule.free_symbols for rule in rules))
        coordinates = set().union(*(term.free_symbols for term in story.formal_amounts.values()),
                                  *(row.free_symbols for row in story.formal_rules))
        letters.extend(sorted(coordinates & mentioned, key=sp.default_sort_key))
    try:
        found = sp.linsolve(rules, letters) if rules else sp.FiniteSet(tuple(letters))
    except ValueError:
        return None
    if not found or len(found) != 1:
        return None
    values = dict(zip(letters, next(iter(found)), strict=True))
    if story.formal_amounts or story.formal_rules:
        from core.cognition.story_equations import proved_projection

        value = proved_projection(story, rules, sp.sympify(target), values)
        if value is None:
            return None
    else:
        value = sp.simplify((sp.Integer(0) + target).subs(values))
    begun = {story.amounts[key] for key in story.unsaid if key in story.amounts}
    if value.free_symbols and value.free_symbols <= begun:
        # Nobody said there was any before the first came.
        value = value.subs(dict.fromkeys(begun, 0))
    if value.free_symbols or value.is_negative or wanted in story.whole_numbers and not value.is_Integer:
        return None
    for (_, what), letter in story.amounts.items():
        worth = values[letter]
        if not worth.free_symbols and (worth.is_negative or what.split("|")[0] in story.counted and not worth.is_Integer):
            return None
    return value, unit
