"""The chance of what is drawn: "There are 3 red marbles and 2 blue ones in a bag. Sam picks two of them. How likely is it that both are
red?". What the bag holds, how many are drawn, whether they are put back and what is hoped for are each read from the grammar, and the
chance is counted exactly (core/reasoning/counting_samples.py). A number or a condition that is not one of these leaves it open.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.cognition.thrown_at_random import chance_of_a_throw
from core.cognition.sample_events import by_position, uniformity
from core.reasoning.counting_samples import probability_of_sample
from core.reasoning.position_samples import position_probability

__all__ = ["Chance", "asked_of_a_draw"]

_BOUNDS = {("at", "least"): (0, None), ("at", "most"): (None, 0), ("more", "than"): (1, None), ("fewer", "than"): (None, -1), ("less", "than"): (None, -1), ("exactly",): (0, 0)}


class _NotReadError(Exception):
    """A part of the draw that was not read."""


@dataclass(frozen=True, slots=True)
class Chance:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@functools.lru_cache(maxsize=256)
def _means(verb: str, *kinds: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb in kinds or bool(an_act_of(verb, most=1, **dict.fromkeys(kinds, 0)))


def _draws(verb: str) -> bool:
    return verb in ("draw", "pull", "reach", "grab", "deal") or _means(verb, "take", "pick", "choose", "select", "remove")


def _number(word: Any) -> int | None:
    from core.utils.english_cardinals import read_spoken_integer

    said = word.lower_.split("-")[0]  # "a 4-person committee"
    return int(said) if said.isdigit() else read_spoken_integer(said) if word.pos_ == "NUM" or said != word.lower_ else None


def _called(word: Any) -> str:
    from core.language.what_a_word_names import one_of_them

    return word.lower_ if word.pos_ == "ADJ" or word.tag_ in ("VBN", "VBG", "VBD") else one_of_them(word.lower_) or word.lemma_.lower()


def _sorts(words: Sequence[Any]) -> tuple[dict[str, int], str, set[int]]:
    """What there is to draw from: how many of each sort, what they all are, and the words that said so.

    The sorts stand together: "3 red and 2 blue marbles", "4 boys and 6 girls". A number that stands elsewhere is of something else."""
    lists: list[list[tuple[int, range]]] = []
    closed = False
    for at, one in enumerate(words):
        if (many := _number(one)) is None or "-" in one.text or one.i + 1 < len(one.doc) and one.nbor().text == "-":
            continue  # "a 4-person committee" is no four of a sort
        stop = at + 1
        while (stop < len(words)
               and words[stop].sent.start == one.sent.start
               and (words[stop].pos_ in ("ADJ", "NOUN", "PROPN") or words[stop].dep_ == "amod")
               and words[stop].lower_ != "random"):
            stop += 1
        if stop == at + 1:
            continue
        between = [each.lower_ for each in one.doc[words[lists[-1][-1][1].stop - 1].i + 1:one.i]] if lists else []
        # A list goes on over its commas and ends with what comes after its "and".
        if between and not closed and set(between) <= {",", "and"}:
            lists[-1].append((many, range(at, stop)))
            closed = "and" in between
        else:
            lists.append([(many, range(at, stop))])
            closed = False
    whole = [one for one in lists if len(one) > 1]
    if len(whole) != 1:
        raise _NotReadError("what there is to draw from")
    if len(whole[0]) > 2 and whole[0][0][0] == sum(many for many, _ in whole[0][1:]) and _all_of_them(*(words[where.stop - 1] for _, where in whole[0])):
        whole[0].pop(0)  # "10 members: 5 boys and 5 girls"
    runs = [(many, list(words[where.start + 1:where.stop])) for many, where in whole[0]]
    ends = {run[-1].lemma_.lower() for _, run in runs if run[-1].pos_ in ("NOUN", "PROPN")}
    last = runs[-1][1]
    ones = len(ends) == 2 and "one" in ends and last[-1].lemma_.lower() == "one"  # "4 white marbles and 6 black ones"
    unit = "" if len(last) < 2 or last[-1].pos_ not in ("NOUN", "PROPN") or len(ends) != 1 + ones else next(iter(ends - {"one"} or ends))
    held: dict[str, int] = {}
    for many, run in runs:
        sort = " ".join(_called(one) for one in run if one.lemma_.lower() not in ({unit, "one"} if ones else {unit}))
        if not sort or sort in held or many < 1:
            raise _NotReadError(sort)
        held[sort] = many
    return held, unit, {at for _, where in whole[0] for at in where} | {at - 1 for _, where in whole[0][1:] for at in where[:1]}


def _all_of_them(first: Any, *others: Any) -> bool:
    """Whether the first of a list is what all the others are, and not one more beside them that happens to be as many: "10 members: 5 boys and
    5 girls", and not "5 forks, 3 knives and 2 spoons"."""
    from core.language.what_a_word_names import first_sense_is_a, names_a_kind_of

    if first.i + 1 < len(first.doc) and first.nbor().text in (":", "-", "–", "—", "("):
        return True
    names = [one.lemma_.lower() for one in others if one.pos_ in ("NOUN", "PROPN")]
    if first.lemma_.lower() == "member":
        return True  # whoever is in a group is a member of it, whatever else they are
    if all(name == first.lemma_.lower() or names_a_kind_of(name, first.lemma_.lower()) for name in names):
        return True
    if all(first_sense_is_a(name, "person") for name in (first.lemma_.lower(), *names)):
        raise _NotReadError("whether they are all of them")
    return False


def _put_back(words: Sequence[Any]) -> bool:
    """Whether each is put back before the next is drawn. Where nothing is said of it, those drawn are drawn together."""
    lows = [one.lower_ for one in words]
    puts = [at for at, one in enumerate(words) if one.lemma_.lower() in ("replacement", "replace", "return") or one.lemma_.lower() == "put" and "back" in lows[at:]]
    if not puts:
        return False
    denied = any(one.dep_ == "neg" or one.lower_ in ("without", "not", "no", "never") for one in words[max(0, puts[0] - 4):puts[0] + 1])
    return not denied


def _is_put_back(word: Any) -> bool:
    """Whether the word is of what is put back or not: "without putting the first back" sets no condition."""
    return any(one.lemma_.lower() in ("put", "replace", "return") for one in (word.head, word.head.head)) and word.dep_ in ("dobj", "amod", "advmod")


def _hoped(words: Sequence[Any], held: dict[str, int], unit: str, drawn: int, unlike: Sequence[str]) -> list[dict[str, tuple[int, int]]]:
    """Each way in which what is hoped for comes about, as how many there may be of each sort."""
    _nothing_over(words, held, unit, unlike)
    lows = [one.lower_ for one in words]
    anything = dict.fromkeys(held, (0, drawn))
    if "same" in lows or "different" in lows:
        raise _NotReadError("the scope of the group relation was not read")
    if "each" in lows and drawn == len(held) and ("one" in lows or "1" in lows):
        return [dict.fromkeys(held, (1, 1))]
    named = [(at, sort) for sort in held for parts in [sort.split()] for at in range(len(words) - len(parts) + 1)
             if all(part in (one.lower_, one.lemma_.lower()) for part, one in zip(parts, words[at:], strict=False))]
    if not named:
        raise _NotReadError(lows)
    if len({sort for _, sort in named}) != len(named):
        raise _NotReadError(lows)
    limits = dict(anything)
    begins = 0
    for at, sort in sorted(named):
        before = words[begins:at]
        begins = at + len(sort.split())
        said = [one.lower_ for one in before]
        many = next((number for one in reversed(before) if (number := _number(one)) is not None), None)
        if {"or", "if"} & set(said):
            raise _NotReadError(said)
        if any(one in ("neither", "none", "no", "not") for one in said) or said[-3:-1] == ["other", "than"] or said[-2:] in (["other", "than"], ["anything", "but"]):
            if "other" in said and drawn != 1:
                raise _NotReadError(said)
            limits[sort] = 0, 0
            continue
        if many is None and any(one in ("both", "all", "only", "entirely") for one in said) or many is None and len(named) == 1 and "every" in said:
            many = drawn
        if many is None and drawn == 1:
            many = 1
        if many is None:
            raise _NotReadError(said)
        bound = next((shift for phrase, shift in _BOUNDS.items() if any(tuple(said[start:start + len(phrase)]) == phrase for start in range(len(said)))), (0, 0))
        limits[sort] = (0 if bound[0] is None else many + bound[0]), (drawn if bound[1] is None else many + bound[1])
    return [limits]


#: What a hope may say besides the sorts themselves.
_SAID_OF_ANY = frozenset({"one", "probability", "chance", "likely", "likelihood", "odds", "random", "least", "most", "more", "few", "less", "both", "all", "same", "different", "each", "every", "other"})
#: How the answer is to be written, which is no part of the hope.
_HOW_TO_WRITE_IT = frozenset({"answer", "fraction", "common", "term", "low", "simple", "form"})


def _nothing_over(words: Sequence[Any], held: dict[str, int], unit: str, unlike: Sequence[str]) -> None:
    """Raise where a hope speaks of something the bag was not said to hold, or of what sort of thing another is."""
    from core.language.what_a_word_names import names_a_kind_of

    known = {word for sort in held for word in sort.split()} | {unit, *unlike} | _SAID_OF_ANY | _HOW_TO_WRITE_IT
    for one in words:
        word = one.lemma_.lower()
        if one.pos_ not in ("NOUN", "PROPN", "ADJ") or word in known or one.lower_ in known:
            continue
        # "The same color", "one of each kind": the word for what the sorts are; "the committee" is those drawn.
        if any(lower in ("same", "different", "each", "of") for lower in (other.lower_ for other in one.children)) or word in ("color", "kind", "type", "sort") or one.dep_ in ("nsubj", "nsubjpass") and names_a_kind_of(word, "group"):
            continue
        raise _NotReadError(one.text)


@functools.lru_cache(maxsize=8)
def asked_of_a_draw(text: str) -> Chance | None:
    """The chance ``text`` asks for of drawing certain things at random; None where a part of it was not read."""
    from core.language.english_grammar import parse

    if text.count("?") > 1 or len(text) > 2_000 or (document := parse(text)) is None:
        return None
    literal = _draw_as_stated(document)
    if literal is not None or not text.rstrip().endswith("?"):
        return literal
    return _repair_a_draw(text, document)


def _repair_a_draw(text: str, document: Any) -> Chance | None:
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.complete_readings import changes_in, complete_reading, original_span
    from core.language.english_grammar import parse

    words = [one for one in document if not one.is_punct and not one.is_space]
    if not any(one.pos_ == "VERB" and _draws(one.lemma_) for one in words):
        return None
    try:
        inventory, unit, context = _sorts(words)
    except _NotReadError:
        return None
    sentences = tuple(sentences_by_their_marks(document))
    if not sentences:
        return None
    protected = ((0, sentences[-1].start_char),) + tuple(
        (token.idx, token.idx + len(token.text)) for at, token in enumerate(words)
        if at in context or token.pos_ in ("NUM", "PROPN")
    )

    def replay(candidate: str) -> Chance | None:
        if candidate == text or (parsed := parse(candidate)) is None:
            return None
        parsed_words = [one for one in parsed if not one.is_punct and not one.is_space]
        try:
            found, described, _ = _sorts(parsed_words)
        except _NotReadError:
            return None
        return _draw_as_stated(parsed, categorized_only=True) if found == inventory and described == unit else None

    if (result := complete_reading(text, replay, protected=protected)) is None:
        return None
    reading, edits = result
    try:
        answers = tuple((original_span(span, edits), answer) for span, answer in reading.answers)
    except ValueError:
        return None
    return Chance(answers, f"{changes_in(text, edits)}. {reading.how}")


def _draw_as_stated(document: Any, *, categorized_only: bool = False) -> Chance | None:
    from core.cognition.who_is_spoken_of import sentences_by_their_marks

    words = [one for one in document if not one.is_punct and not one.is_space]
    asks = next((at for at, one in enumerate(words) if one.lemma_.lower() in ("probability", "chance", "likely", "likelihood") or one.lower_ == "odds"), None)
    if asks is None:
        return None
    asked = next(span for span in sentences_by_their_marks(document) if span.start <= words[asks].i < span.end)
    if not categorized_only and any(one.lemma_ in ("uniform", "uniformly") for one in words):
        from core.cognition.uniform_sampling import asked_for_uniform

        if continuous := asked_for_uniform(document.text, (asked.start_char, asked.end_char)):
            return continuous
    if not categorized_only and (thrown := chance_of_a_throw(words[:asks], words[asks + 1:])) is not None:
        chance, throws, faces = thrown
        return Chance((((asked.start_char, asked.end_char), f"{chance}."),), f"Each throw shows one of {faces} faces that are all as likely, and every way {throws} can fall was counted.")
    try:
        held, unit, used = _sorts(words)
        others = [one for at, one in enumerate(words[:asks]) if at not in used]
        hope = [one for at, one in enumerate(words) if at > asks and at not in used]
        if min(used) > asks:
            # "Of drawing a blue sock from a drawer with 6 blue socks and 9 white ones": what is drawn from comes after what is hoped for.
            ends = next((at for at, one in enumerate(hope) if one.lower_ in ("from", "out") and one.i < words[min(used)].i), None)
            if ends is None or any(one.pos_ in ("ADJ", "NUM") for one in hope[ends:] if one.i > words[max(used)].i):
                raise _NotReadError("what is hoped for")
            hope = hope[:ends]
        drawing = [one for one in (*others, *hope) if one.pos_ == "VERB" and _draws(one.lemma_.lower())]
        drawn_in = {one.sent.start for one in drawing if one in others}
        told = [number for one in others if (number := _number(one)) is not None and (one.sent.start in drawn_in or number != sum(held.values()))]
        single = [one for one in (others if drawn_in else hope) if one.lower_ in ("a", "an") and one.head.lemma_.lower() in {unit, "one", *(sort.split()[-1] for sort in held)}]
        single += [one for one in others if one.lower_ == "one" and one.sent.start in drawn_in]
        if drawing and not drawn_in and not told:
            told = [number for one in hope if (number := _number(one)) is not None]
        if not drawing or len(told) > 1 or not told and not single:
            raise _NotReadError("how many are drawn")
        drawn = told[0] if told else 1
        if any(one.lower_ == "another" for one in others):
            # "Draws a marble, puts it back, and draws another."
            if told or sum(one in others for one in drawing) != 2:
                raise _NotReadError("more than one drawing")
            drawn = 2
        conditional = {"if", "until", "unless", "given", "then", "after"}
        if any(one.lower_ in conditional | {"first", "second"} and
               not (one.lower_ == "if" and one.i < drawing[0].i or _is_put_back(one)) for one in others):
            raise _NotReadError("a condition")
        if any(one.lower_ in conditional for one in hope):
            raise _NotReadError("a condition")
        # What was drawn may go by a word of its own: two students, of the boys and girls.
        called = [each.head.lemma_.lower() for each in others if each.sent.start in drawn_in and _number(each) is not None and each.dep_ == "nummod"]
        back = _put_back(others + hope)
        nouns = frozenset({unit, "one", *called})
        sizes = tuple(held.values())
        sorts = tuple(held)
        if event := by_position(hope, sorts, nouns, _called):
            whole = position_probability(sizes, drawn, event, replacement=back)
        elif same := uniformity(hope, nouns, sorts, drawn):
            kind, negative = same
            if kind == "different":
                whole = probability_of_sample(sizes, ((0, 1),) * len(sizes), drawn, replacement=back)[0]
            else:
                whole = sum(probability_of_sample(sizes, tuple((drawn, drawn) if i == j else (0, 0)
                            for j in range(len(sizes))), drawn, replacement=back)[0] for i in range(len(sizes)))
            if negative:
                whole = 1 - whole
        else:
            from core.utils.english_cardinals import read_spoken_ordinal

            if any(read_spoken_ordinal(one.lower_) is not None for one in hope):
                raise _NotReadError("an unread position")
            ways = _hoped(hope, held, unit, drawn, called)
            whole = Fraction(0)
            for limits in ways:
                if all(low <= high for low, high in limits.values()):
                    whole += probability_of_sample(sizes, tuple((max(0, low), max(0, high)) for low, high in limits.values()), drawn, replacement=back)[0]
    except (_NotReadError, ValueError):
        return None
    return Chance((((asked.start_char, asked.end_char), f"{whole}{f' ({whole.numerator} to {whole.denominator - whole.numerator})' if words[asks].lower_ == 'odds' else ''}."),), f"Every way of drawing {drawn} of the {sum(held.values())} was counted, {'each put back before the next' if back else 'none of them put back'}.")
