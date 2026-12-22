"""What follows from what a text says about some individuals, read through her grammar and worked out by her constraint engine.

"The artist is next to the person who likes daisies", "Ines says exactly two of Bo, Cal and Di are lying" and "if the red
valve is open, the blue one is closed" each say something of a few individuals. A sentence is taken apart into who is spoken
of and what is said of them:

- An individual is known by its description: a name, "the baker", "the person who owns the kite". Two descriptions are of one
  individual only where the text says so.
- What is said is one of a few forms: two descriptions are of one individual, one stands somewhere beside another in an order,
  something is so of one, a number of them, or a claim is made by one of them.
- A list ("Everyone drinks a different drink: tea, milk, cocoa") gives descriptions no two of which are of one individual.

Three things keep a wrong reading from being served as worked out:

- A sentence is read only where every word of it had a part in the reading. One left over leaves the sentence unread.
- What follows from some statements follows from more of them, so an answer they force stands beside a statement that was not
  read. That something is NOT settled is said only where every statement was read.
- Statements that cannot all hold were misread or are wrong, and nothing is said to follow from them.

No model reads or decides anything here. The words that give an order in space or time ("left", "before", "between") are
prepositions and adverbs of a closed class; what they mean is in ``_WAY`` and ``_reads_a_place``.
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.reasoning.what_is_said import NOT_SETTLED, TRUTHFUL

__all__ = ["Asked", "Part", "Said", "what_is_said"]

Key = frozenset[str]
#: What a sentence says, in the form core/reasoning/what_is_said.py works on.
Claim = list[Any]
#: The least and the most of a group that are meant, None standing for all of it.
Many = tuple[int, int | None]
#: Which way an order runs: -1 is nearer its start.
_WAY = {"left": -1, "before": -1, "ahead": -1, "earlier": -1, "right": 1, "after": 1, "behind": 1, "later": 1}
_EVERY = frozenset({"each", "every", "everyone", "everybody"})
_AT_ONCE = frozenset({"immediately", "directly", "just", "right"})
_ANYWHERE = frozenset({"somewhere", "anywhere"})
#: English opens a yes-or-no question with one of these. The grammar has taken "Do" before a name for part of the name.
_ASKS = frozenset({"am", "is", "are", "was", "were", "do", "does", "did", "has", "have", "had", "can", "could", "will", "would",
                   "shall", "should", "may", "might", "must"})
_ENDS_IT = frozenset({".", "?", "!"})
_ENDS_A_SENTENCE = re.compile(r"[.?!\n]")
_HOW_MANY = frozenset({"all", "both", "each", "none", "neither"})
_AN_ORDER = frozenset({"row", "line", "queue"})
_A_RING = frozenset({"circle", "ring", "round", "circular"})
_OPENS_A_CLAUSE = frozenset({"who", "that", "which", "whose"})
_SAID_OF_IT = frozenset({"NOUN", "PROPN", "ADJ", "NUM", "VERB"})
_MADE_OF = frozenset({"NOUN", "PROPN", "ADJ", "NUM"})


@dataclass(frozen=True, slots=True)
class Part:
    """One thing a question asks: whether a statement holds, or where whoever it names stands; and the words to answer it in."""

    name: str
    what: Claim | str
    whom: str
    verb: str
    rest: str

    def answered(self, came_to: str) -> str:
        """The answer as a sentence that stands without the question."""
        whom = self.whom[:1].upper() + self.whom[1:]
        if isinstance(self.what, str):
            if came_to == NOT_SETTLED:
                return f"Where {self.whom} {self.verb} is {came_to}."
            return f"{whom} {self.verb} at {self.rest} {came_to}."
        if came_to == NOT_SETTLED:
            return f"Whether {self.whom} {self.verb} {self.rest} is {came_to}."
        return f"{whom} {self.verb}{'' if came_to == 'yes' else ' not'} {self.rest}."


@dataclass(frozen=True, slots=True)
class Asked:
    """One question: where it is, and what it asks."""

    span: tuple[int, int]
    parts: list[Part]


@dataclass(slots=True)
class Said:
    """What a text says of its individuals, the sentences that say it, those that bear on it and were not read, and what is asked."""

    places: int
    ring: bool
    apart: list[list[str]]
    claims: list[Claim] = field(default_factory=list)
    premises: list[str] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)
    asked: list[Asked] = field(default_factory=list)

    def problem(self, request: str) -> dict[str, Any]:
        """All of it in the form her engine for statements takes."""
        return {
            "places": self.places, "ring": self.ring, "apart": self.apart, "claims": self.claims, "all_read": not self.unread,
            "asked": [{"words": request[slice(*one.span)].rstrip(" ?"),
                       "parts": [{"name": part.name, "who": part.what, "statement": None} if isinstance(part.what, str)
                                 else {"name": part.name, "who": "", "statement": part.what} for part in one.parts]}
                      for one in self.asked],
        }


@dataclass(frozen=True, slots=True)
class _Item:
    """A word, or the description of an individual."""

    token: Any
    key: Key | None = None
    listed: str = ""
    #: Whom else it may describe, where the text does not say which.
    instead: tuple[Key, ...] = ()
    #: The description as it was written.
    words: str = ""

    @property
    def low(self) -> str:
        return "" if self.key is not None else self.token.lower_

    @property
    def lemma(self) -> str:
        return "" if self.key is not None else self.token.lemma_.lower()




@dataclass(slots=True)
class _Text:
    """What the whole text gives its sentences: the word for what it is about, its lists, its places, what excludes what."""

    kind: frozenset[str] = frozenset()
    lists: list[tuple[frozenset[str], tuple[str, ...]]] = field(default_factory=list)
    places: int = 0
    ring: bool = False
    place_word: frozenset[str] = frozenset({"position", "place", "spot"})
    opposed: dict[Key, Key] = field(default_factory=dict)
    truth: Key | None = None
    #: Words that are a name wherever they stand: "Amberly" opens a sentence as an adverb would.
    names: frozenset[str] = frozenset()
    #: Whoever is spoken of by a place ("the person at the 3rd position"), and which place, from 0.
    by_place: dict[str, int] = field(default_factory=dict)
    #: How the text speaks of those in each list, learned from the ones that stand in no other: "eats", "likes".
    spoken: dict[frozenset[str], set[frozenset[str]]] = field(default_factory=dict)
    #: Each word's one root in this text. The grammar gives "skating" one root as a noun and another as a verb, and which it
    #: takes it for differs from sentence to sentence, so one rink would be two.
    roots: dict[str, str] = field(default_factory=dict)

    def root(self, token: Any) -> str:
        return self.roots.get(token.lower_, token.lemma_.lower())


def _name(key: Key) -> str:
    return " ".join(sorted(key))


def _by_its_place(key: Key, text: _Text) -> int | None:
    """The place that "the 6th position" or "the third seat" describes, counted from 0."""
    from core.reasoning.positional_constraints import _ORDINALS

    if len(key) != 2 or not key & text.place_word:
        return None
    word, = key - text.place_word
    if word in _ORDINALS:
        return _ORDINALS.index(word)
    counted = re.fullmatch(r"(\d+)(?:st|nd|rd|th)", word)
    return int(counted[1]) - 1 if counted else None


def _of_a_list(value: str, about: frozenset[str]) -> Key:
    """A value of a list, by what the list is of too: skiing the hobby and skiing the sport are two descriptions."""
    return frozenset({f"{value.lower()} of {' '.join(sorted(about))}"})


def _said_of(tokens: Sequence[Any]) -> Key:
    return frozenset(one.lemma_.lower() for one in tokens if one.pos_ in _SAID_OF_IT)


class _Sentence:
    """One sentence, its words gathered into descriptions, read by descent."""

    def __init__(self, tokens: Sequence[Any], text: _Text) -> None:
        self.text = text
        self.tokens = [one for one in tokens if not one.is_space]
        self.listed = self._listed()
        self.items = self._gathered()

    def _listed(self) -> dict[int, tuple[int, str]]:
        """Where a listed value is named: from its first word to after its last."""
        found: dict[int, tuple[int, str]] = {}
        if not self.tokens:
            return found
        begins, plain = self.tokens[0].idx, self.tokens[0].doc.text
        starts = {one.idx: at for at, one in enumerate(self.tokens)}
        stops = {one.idx + len(one.text): at + 1 for at, one in enumerate(self.tokens)}
        said = plain[begins:max(stops)]
        taken: set[int] = set()
        values = sorted({value for _, values in self.text.lists for value in values}, key=len, reverse=True)
        # As it is written before in other capitals, and that before one of several: Rose is a name where roses are flowers.
        for form, held in ((str, said), (str.lower, said.lower()), (lambda value: _singular(value.lower()), said.lower())):
            for value in values:
                for place in re.finditer(re.escape(form(value)), held):
                    at, stop = starts.get(begins + place.start()), stops.get(begins + place.end())
                    if at is not None and stop is not None and not taken & set(range(at, stop)):
                        found[at] = (stop, value)
                        taken |= set(range(at, stop))
        return found

    def _run(self, at: int) -> tuple[int, list[Any], list[str]]:
        """The words of one noun phrase from ``at``, and the listed values among them."""
        words, values = [], []
        while at < len(self.tokens):
            token = self.tokens[at]
            if at in self.listed:
                at, value = self.listed[at]
                values.append(value)
                continue
            inside = token.text == "-" and words or token.tag_ == "VBG" and at + 1 < len(self.tokens) and (
                self.tokens[at + 1].pos_ in ("NOUN", "PROPN"))
            if token.text in self.text.names:
                inside = True
            if frozenset({self.text.root(token)}) in self.text.opposed or token.pos_ not in _MADE_OF and not inside:
                break
            words.append(token)
            at += 1
        return at, words, values

    def _description(self, at: int) -> tuple[int, _Item] | None:
        """The individual described from ``at``, with the clause or phrase that tells it apart."""
        begins = self.tokens[at]
        if begins.lower_ in ("the", "a", "an"):
            at += 1
        at, words, values = self._run(at)
        if not words and not values or all(one.pos_ == "NUM" for one in words) and not values:
            return None
        of_the_kind = bool(words) and words[-1].lemma_.lower() in self.text.kind
        if at < len(self.tokens):
            here = self.tokens[at]
            after = at + 1
            if here.lower_ in _OPENS_A_CLAUSE and not values or of_the_kind and here.tag_ == "VBG":
                verbs = [] if here.lower_ in _OPENS_A_CLAUSE else [here]
                while after < len(self.tokens) and (self.tokens[after].pos_ in ("VERB", "AUX") or here.lower_ == "whose"
                                                    and self.tokens[after].pos_ in _MADE_OF) and after not in self.listed:
                    verbs.append(self.tokens[after])
                    after += 1
                if after < len(self.tokens) and self.tokens[after].pos_ == "ADP":
                    after += 1
                if after < len(self.tokens) and self.tokens[after].pos_ in ("DET", "PRON") and after not in self.listed:
                    after += 1
                stop, more, named = self._run(after)
                if not verbs or stop == after or any(one.dep_ == "neg" for one in self.tokens[at:stop]):
                    return None
                return stop, self._individual(begins, [*words, *(one for one in verbs if one.pos_ != "AUX"), *more], named)
            if of_the_kind and here.pos_ == "ADP" and not values and after < len(self.tokens):
                if self.tokens[after].pos_ == "DET":
                    after += 1
                stop, more, named = self._run(after)
                if stop > after and not any(one.lemma_.lower() in _WAY or one.lemma_.lower() in ("end", "middle") for one in more):
                    return stop, self._individual(begins, [*words, *more], named)
        return at, self._individual(begins, words, values)

    def _individual(self, begins: Any, words: Sequence[Any], values: Sequence[str]) -> _Item:
        told = frozenset(one.lower_ if one.pos_ == "PROPN" or one.text in self.text.names else self.text.root(one)
                         for one in words if one.text != "-")
        if len(values) == 1:
            value, = values
            # One value may stand in two lists. A noun beside it says which ("whose hobby is skiing"), and so does how the text
            # speaks of the others in each: whoever "eats kiwis" has them for a fruit where the rest of the fruit is eaten and
            # the animals are liked. Where neither tells, it is one or the other.
            of = [about for about, held in self.text.lists if value in held]
            nouns = {self.text.root(one) for one in words if one.pos_ == "NOUN"}
            how = frozenset(self.text.root(one) for one in words)
            if len(of) == 1:
                self.text.spoken.setdefault(of[0], set()).add(how)
            fits = [about for about in of if len(of) == 1 or nouns & about]
            if len(fits) != 1:
                fits = [about for about in of if how in self.text.spoken.get(about, ())]
            keys = [_of_a_list(value, about) for about in (fits or of)]
            return _Item(begins, keys[0], value, tuple(keys[1:]))
        told -= self.text.kind if told - self.text.kind else frozenset()
        key = told | {value.lower() for value in values}
        if self.text.places and (there := _by_its_place(key, self.text)) is not None:
            self.text.by_place[_name(key)] = there
        return _Item(begins, key)

    def _gathered(self) -> list[_Item]:
        items: list[_Item] = []
        at = 0
        while at < len(self.tokens):
            token = self.tokens[at]
            if at == 0 and token.lower_ in _ASKS and self.tokens[-1].text == "?":
                items.append(_Item(token))
                at += 1
                continue
            starts = at in self.listed or token.text in self.text.names or token.pos_ in ("NOUN", "PROPN", "ADJ") or (
                token.lower_ in ("the", "a", "an") and at + 1 < len(self.tokens))
            alone = frozenset({self.text.root(token)}) in self.text.opposed
            order = token.lemma_.lower() in _WAY or token.lower_ in ("the",) and at + 1 < len(self.tokens) and (
                self.tokens[at + 1].lemma_.lower() in {*_WAY, "end", "truth", "middle", "far", "leftmost", "rightmost"})
            gathered = self._description(at) if starts and not alone and not order and token.lemma_.lower() not in (
                "next", "truth", "end", "middle", "opposite", "adjacent", "same", "other", "different", "order", *_HOW_MANY) else None
            if gathered is None:
                items.append(_Item(token))
                at += 1
            else:
                stop, item = gathered
                last = self.tokens[stop - 1]
                items.append(replace(item, words=token.doc.text[token.idx:last.idx + len(last.text)]))
                at = stop
        return items


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


# ── what a clause says ───────────────────────────────────────────────────────


def _without_marks(items: Sequence[_Item]) -> list[_Item]:
    kept = list(items)
    while kept and kept[-1].key is None and kept[-1].token.is_punct:
        kept.pop()
    while kept and kept[0].key is None and kept[0].token.is_punct:
        kept.pop(0)
    return kept


def _parts(items: Sequence[_Item], joint: str) -> list[list[_Item]]:
    parts: list[list[_Item]] = [[]]
    for item in items:
        if item.low == joint:
            parts.append([])
        else:
            parts[-1].append(item)
    return [_without_marks(part) for part in parts]


def _group(items: Sequence[_Item]) -> tuple[list[Key], int] | None:
    """The individuals named together from the start of ``items`` ("A, B and C all"), and where they stop."""
    found: list[Key] = []
    at = 0
    while at < len(items):
        item = items[at]
        if item.key is not None and (at == 0 or items[at - 1].key is None):
            found.append(item.key)
        elif not (item.low in (",", "and") and found):
            break
        at += 1
    while at and items[at - 1].key is None:
        at -= 1
    return (found, at) if found else None


def _how_many(items: Sequence[_Item]) -> tuple[Many, int] | None:
    """How many of a group are meant ("only one", "all three", "none", "at least two"), and where that stops."""
    from core.cognition.how_much_is_allowed import _side, number_said

    way, at, number, every = 0, 0, None, None
    inclusive = True
    while at < len(items) and items[at].key is None and items[at].low != "of":
        item = items[at]
        if (said := number_said(item.token)) is not None and said.denominator == 1:
            number = int(said)
        elif item.low in ("all", "both", "each"):
            every = True
        elif item.low in ("none", "neither"):
            every = False
        elif (side := _side(item.low)) is not None:
            way, inclusive = side
        elif item.low not in ("only", "exactly", "just", "precisely", "at", "than", "the"):
            return None
        at += 1
    if every is not None:
        if way:
            return None
        return (-1, None) if every else (0, 0), at
    if number is None:
        return None
    if not way:
        return (number, number), at
    if way > 0:
        return (number if inclusive else number + 1, None), at
    return (0, number if inclusive else number - 1), at


@dataclass(slots=True)
class _Told:
    """A clause that may lack its group or what is said of it, which the clause it is joined to has."""

    many: Many | None
    group: list[Key] | None
    said: tuple[Key, bool] | None


def _is_so(items: Sequence[_Item], text: _Text) -> tuple[Key, bool] | None:
    """What a verb phrase says ("tells the truth", "is open", "does not lie"), and whether it says or denies it."""
    denies = False
    told: set[str] = set()
    for item in items:
        if item.key is not None:
            told |= item.key
        elif item.low in ("not", "n't", "never"):
            denies = not denies
        elif item.token.pos_ in _SAID_OF_IT and item.lemma not in ("be", "do"):
            told.add(text.root(item.token))
        elif item.token.pos_ in ("AUX", "DET", "PART") or item.lemma in ("be", "do", "always", "all", "both", "ever"):
            continue
        else:
            return None
    if not told:
        return None
    key = frozenset(told)
    return _one_way_round(key, denies, text)


def _one_way_round(key: Key, denies: bool, text: _Text) -> tuple[Key, bool]:
    """A thing and its opposite are one thing said two ways, so that "is shut" is "is not open"."""
    from core.language.what_a_word_names import opposites

    if (other := text.opposed.get(key)) is not None:
        first = text.truth or min(key, other, key=sorted)
        return first, denies != (key == first)
    if len(key) == 1:
        word, = key
        against = {word, *(opposites(word) or ())}
        for known in text.opposed:
            if len(known) == 1 and known <= against:
                return _one_way_round(known, not denies, text)
    return key, not denies


def _told(items: Sequence[_Item], text: _Text) -> _Told | None:
    items = _without_marks(items)
    many, at = None, 0
    if (read := _how_many(items)) is not None and read[1]:
        many, at = read
        if at < len(items) and items[at].low == "of":
            at += 1
    group = None
    if at < len(items) and items[at].low in ("them", "these", "those"):
        at += 1
    elif (named := _group(items[at:])) is not None:
        group, stop = named
        at += stop
    if many is None and group is None:
        return None
    if at < len(items) and items[at].low in ("all", "both") and many is None:
        at += 1
    rest = items[at:]
    said = _is_so(rest, text) if rest else None
    if rest and said is None:
        return None
    return _Told(many, group, said)


def _counted(told: _Told, text: _Text) -> Claim | None:
    if told.group is None or told.said is None:
        return None
    key, so = told.said
    what = TRUTHFUL if key == text.truth else _name(key)
    claims = [["so", _name(one), what, so] for one in told.group]
    if len(claims) == 1 and told.many is None:
        return claims[0]
    # "All" is as many as there are, however many that is.
    least, most = told.many or (-1, None)
    of = len(claims)
    return ["count", claims, of if least < 0 else least, of if most is None else most]


def _clause(items: Sequence[_Item], text: _Text) -> Claim | None:
    """What ``items`` say, or None where any word of them is left over."""
    items = _without_marks(items)
    if len(items) < 2:
        return None
    if items[0].low == "if":
        cut = next((at for at, item in enumerate(items) if item.low in ("then", ",")), None)
        if cut is None:
            return None
        given, then = _clause(items[1:cut], text), _clause([one for one in items[cut:] if one.low != "then"], text)
        return None if given is None or then is None else ["count", [given, ["not", then]], 0, 1]
    if items[0].key is not None and items[1].key is None and items[1].token.pos_ == "VERB" and _is_saying(items[1].lemma):
        at = 3 if len(items) > 2 and items[2].low == "that" else 2
        while at < len(items) and items[at].low in (",", ":", '"', "“"):
            at += 1
        claimed = _clause(items[at:], text) if text.truth else None
        return None if claimed is None else ["says", _name(items[0].key), claimed]
    if items[0].low == "either":
        items = items[1:]
    if len(sides := _parts(items, "or")) == 2:
        first, second = _told(sides[0], text), _told(sides[1], text)
        if first is not None and second is not None:
            first.group, second.group = first.group or second.group, second.group or first.group
            first.said, second.said = first.said or second.said, second.said or first.said
            one, other = _counted(first, text), _counted(second, text)
            return None if one is None or other is None else ["count", [one, other], 1, 2]
        claims = [_clause(side, text) for side in sides]
        return None if None in claims else ["count", claims, 1, len(claims)]
    if (placed := _placed(items, text)) is not None:
        return placed
    if (told := _told(items, text)) is not None and (counted := _counted(told, text)) is not None:
        return counted
    if len(sides := _parts(items, "and")) < 2:
        return None
    claims = [_clause(side, text) for side in sides]
    return None if None in claims else ["count", claims, len(claims), len(claims)]


def _one_way_or_another(items: Sequence[_Item], text: _Text) -> tuple[Claim | None, bool]:
    """What ``items`` say, and whether that is all they say. Where a description may be of either of two, what is known is
    that the sentence holds of one or the other."""
    readings: list[list[_Item]] = [[]]
    for item in items:
        whom = [item, *(replace(item, key=other, instead=()) for other in item.instead)]
        readings = [[*said, replace(one, instead=())] for said in readings for one in whom]
    claims = [_clause(said, text) for said in readings]
    if len(claims) == 1 or None in claims:
        return (claims[0] if len(claims) == 1 else None), True
    return ["count", claims, 1, len(claims)], False


def _is_saying(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb in ("say", "claim", "state") or bool(an_act_of(verb, say=1))


# ── where they stand ─────────────────────────────────────────────────────────


def _placed(items: Sequence[_Item], text: _Text) -> Claim | None:
    """One individual, and where it is: which other it is, beside whom it stands, or at what place."""
    if items[0].key is None or items[1].token.pos_ not in ("AUX", "VERB") or items[1].key is not None:
        return None
    first, rest = items[0].key, list(items[2:])
    if items[1].lemma != "be" and not (text.places and items[1].lemma in ("sit", "stand", "live", "finish", "come", "be")):
        return None
    denies = bool(rest) and rest[0].low in ("not", "n't", "never")
    if denies:
        rest.pop(0)
    if len(rest) == 1 and rest[0].key is not None and (text.lists or text.places):
        return ["one", _name(first), _name(rest[0].key), not denies]
    if len(rest) == 2 and rest[0].low in ("at", "in", "on") and rest[1].key is not None:
        # "Bo is at the hotel" makes Bo the person at the hotel, and "at the 3rd position" the one who is there.
        return ["one", _name(first), _name(rest[1].key), not denies]
    if not text.places:
        return None
    read = _reads_a_place(rest, text)
    if read is None:
        return None
    others, rule = read
    placed = ["place", [_name(first), *map(_name, others)], rule]
    return ["not", placed] if denies else placed


def _reads_a_place(items: Sequence[_Item], text: _Text) -> tuple[tuple[Key, ...], list[Any]] | None:
    """The rule a phrase of place puts on where the ones it names stand. Places count from 0 at the left, or at the start."""
    from core.cognition.how_much_is_allowed import number_said

    of = text.places
    others = tuple(item.key for item in items if item.key is not None)
    words = [item.low for item in items if item.key is None]
    numbers = [int(said) for item in items if item.key is None and (said := number_said(item.token)) is not None and said.denominator == 1]
    left = [word for word in words if word not in ("to", "the", "of", "in", "at", "a", "an", "and") and word not in _ANYWHERE]

    at_once = [word for word in left if word in _AT_ONCE and not (word == "right" and "the" in words)]
    ways = [word for word in left if word in _WAY and word not in at_once]
    if len(others) == 1:
        if left == ["next"] or left == ["beside"] or left == ["adjacent"] or left in (["immediately", "next"], ["directly", "next"]):
            return others, ["beside"]
        if len(ways) == 1:
            # People round a table face its middle, so whoever is at somebody's left hand is the next one clockwise, and which of
            # two is further left has no meaning.
            way = -_WAY[ways[0]] if text.ring else _WAY[ways[0]]
            more = [word for word in left if word not in ways and word not in at_once and word not in text.place_word
                    and word not in ("exactly", "places", "positions", "spots", "seats")]
            if at_once and more == [] and not numbers:
                return others, ["by", way]
            if not at_once and len(numbers) == 1 and len(more) == 1:
                return others, ["by", way * numbers[0]]
            if not at_once and more == [] and not text.ring:
                return others, ["some way", way]
        return None
    if len(others) == 2 and "between" in left:
        rest = [word for word in left if word not in ("between", *_AT_ONCE)]
        if rest == ["that", "order"]:
            return others, ["between", "in that order"]
        if rest == [] and not text.ring:
            return others, ["between", "next to both" if at_once else "either way"]
        return None
    if others or text.ring:
        return None
    ends = [word for word in left if word in ("end", "ends")]
    if ends:
        rest = [word for word in left if word not in ends and word not in ("far", "either", "one", "two")]
        if rest == []:
            return (), ["at", [0, of - 1]]
        if len(rest) == 1 and rest[0] in _WAY:
            return (), ["at", [0 if _WAY[rest[0]] < 0 else of - 1]]
        return None
    if left in (["middle"], ["center"], ["centre"]) and of % 2:
        return (), ["at", [of // 2]]
    if len(numbers) == 1 and len(left) <= 2 and any(word in text.place_word for word in left):
        return (), ["at", [numbers[0] - 1]]
    return None


# ── what the text gives them all ─────────────────────────────────────────────


def _names(sentences: Sequence[Any]) -> Iterator[str]:
    """Words that name somebody: the grammar says so, or they have a capital where no sentence or quotation begins."""
    for sentence in sentences:
        words = [one for one in sentence if not one.is_space]
        for at, one in enumerate(words):
            begins = at == 0 or words[at - 1].is_punct and words[at - 1].text != ","
            if one.text.istitle() and one.is_alpha and len(one.text) > 1 and (one.pos_ == "PROPN" or not begins):
                yield one.text


def _what_it_gives(sentences: Sequence[Any]) -> tuple[_Text, set[int]]:
    """The lists, the places, the word for what the text is about and what excludes what; and the sentences that gave them."""
    from core.cognition.how_much_is_allowed import number_said

    text = _Text()
    text.names = frozenset(_names(sentences))
    seen = Counter((one.lower_, one.lemma_.lower()) for sentence in sentences for one in sentence if one.is_alpha)
    for (word, root), _ in sorted(seen.items(), key=lambda one: (one[1], one[0])):
        text.roots[word] = root
    used: set[int] = set()
    kind = set()
    for at, sentence in enumerate(sentences):
        tokens = [one for one in sentence if not one.is_space]
        opens = next((one for one in tokens[:6] if one.lower_ in _EVERY), None)
        if opens is not None and opens.lower_ in ("each", "every") and opens.i + 1 < len(sentence.doc) and opens.nbor().pos_ == "NOUN":
            kind.add(opens.nbor().lemma_.lower())
        elif opens is not None:
            kind.add("person")
        colon = next((place for place, one in enumerate(tokens) if one.text == ":"), None)
        if opens is not None and colon is not None and any(one.lower_ in ("different", "one") for one in tokens[:colon]):
            values = [value.strip().rstrip(".").strip() for value in sentence.doc.text[tokens[colon].idx + 1:tokens[-1].idx + len(tokens[-1].text)].split(",")]
            values = [re.sub(r"^and\s+", "", value) for value in values if value]
            if len(values) > 1:
                about = frozenset(one.lemma_.lower() for one in tokens[:colon] if one.pos_ in _SAID_OF_IT and one.lower_ != "different")
                text.lists.append((about, tuple(values)))
                used.add(at)
                continue
        counted = [one for one in tokens if one.dep_ == "nummod" and one.head.pos_ == "NOUN" and one.i < one.head.i and number_said(one)]
        if not text.places and counted and any(one.lemma_ in _AN_ORDER or one.lower_ in _A_RING for one in tokens):
            text.places = int(number_said(counted[0]) or 0)
            text.ring = any(one.lower_ in _A_RING for one in tokens)
            kind.add(counted[0].head.lemma_.lower())
            used.add(at)
    text.kind = frozenset(kind | ({"person", "people"} if kind & {"person", "people"} else set()))
    for at, sentence in enumerate(sentences):
        tokens = [one for one in sentence if not one.is_space and not one.is_punct]
        low = [one.lower_ for one in tokens]
        # "Each person either P or Q" is of them all. "Each of them must be either yes or no" is of the words of a reply.
        every = next((place for place, one in enumerate(low) if one in _EVERY), len(low))
        of_all = low[every:every + 1] in (["everyone"], ["everybody"]) or every + 1 < len(tokens) and tokens[every + 1].lemma_.lower() in text.kind
        if of_all and "either" in low[every:] and "or" in low[low.index("either"):] and not text.opposed:
            cut = low.index("or", low.index("either"))
            one = frozenset(text.root(word) for word in tokens[low.index("either") + 1:cut] if word.pos_ in _SAID_OF_IT and word.lemma_ != "be")
            other = frozenset(text.root(word) for word in tokens[cut + 1:] if word.pos_ in _SAID_OF_IT and word.lemma_ != "be")
            if one and other and one != other:
                text.opposed[one], text.opposed[other] = other, one
                text.truth = next((said for said in (one, other) if "truth" in said), text.truth)
                used.add(at)
    return text, used


# ── what is asked ────────────────────────────────────────────────────────────


def _written(items: Sequence[_Item]) -> str:
    """The words of ``items`` as they stand in the text."""
    items = _without_marks(items)
    return items[0].token.doc.text[items[0].token.idx:items[-1].token.idx + len(items[-1].words or items[-1].token.text)] if items else ""


def _questions(items: Sequence[_Item], text: _Text) -> list[Part] | None:
    """What a question asks: whether some claims hold, each under the name of whom it is about, or where one stands."""
    items = _without_marks(items)
    if len(items) < 2:
        return None
    if items[0].low in _ASKS:
        named = _group(items[1:])
        if named is None:
            return None
        group, stop = named
        rest = items[1 + stop:]
        asked: list[Part] = []
        # "Are" and "do" are said of several, and each is answered by itself.
        verb = items[0].low if len(group) == 1 else {"are": "is", "were": "was", "do": "does", "have": "has"}.get(items[0].low, items[0].low)
        for one in group:
            who = next(item for item in items[1:1 + stop] if item.key == one)
            clause = [who, items[0], *rest]
            claim = _clause(clause, text)
            if claim is None:
                return None
            asked.append(Part(who.words if len(group) > 1 else "", claim, who.words, verb, _written(rest)))
        return asked
    asks_where = items[0].low == "where" or any(item.low in ("what", "which") for item in items[:2]) and any(
        item.lemma in text.place_word or item.key is not None and item.key & text.place_word for item in items[:4])
    whom = [item for item in items if item.key is not None and not item.key & text.place_word]
    if text.places and asks_where and len(whom) == 1:
        place = next((word for item in items[:4] for word in sorted((item.key or {item.lemma}) & text.place_word)), "place")
        return [Part("", _name(whom[0].key), whom[0].words, "is", place)] if whom[0].key is not None and not whom[0].instead else None
    return None


def _sentences(document: Any) -> Iterator[Any]:
    """The sentences of a text, by its marks. A line break ends one, and one that stops at a colon goes on with what follows."""
    start = 0
    for token in document:
        broken = token.is_space and "\n" in token.text
        if not (broken or token.text in _ENDS_IT or token.i + 1 == len(document)):
            continue
        words = [one for one in document[start:token.i + 1] if not one.is_space]
        if words and words[-1].text == ":" and token.i + 1 < len(document):
            continue
        if any(not one.is_punct for one in words):
            yield document[start:token.i + (0 if broken else 1)]
        start = token.i + 1


def _past_its_label(sentence: Any) -> list[Any]:
    """The words of ``sentence`` after "Clue 3:" or "Question:", which say what it is and nothing in it."""
    words = [one for one in sentence if not one.is_space]
    colon = next((place for place, one in enumerate(words[:4]) if one.text == ":"), None)
    return words if colon is None or any(one.pos_ in ("VERB", "AUX") for one in words[:colon]) else words[colon + 1:]


def _could_bear_on_it(words: Sequence[Any], said: Said, text: _Text) -> bool:
    """Whether a sentence that was not read could add to the statements: it speaks of one of the individuals, of all of them,
    or of what is said of them. What is in brackets explains the words before it and states nothing."""
    depth, plain = 0, []
    for word in words:
        depth += word.text in ("(", "<", "[")
        if not depth and not word.is_punct:
            plain.append(word)
        depth -= word.text in (")", ">", "]") and depth > 0
    lemmas = {word.lemma_.lower() for word in plain} | {word.lower_ for word in plain}
    spoken_of = {part for who in _individuals(said.claims) for part in who.partition(" of ")[0].split()}
    return bool(lemmas & (spoken_of | text.kind | {"everyone", "everybody", "nobody"})) or any(key <= lemmas for key in text.opposed)


def _individuals(claims: Sequence[Any]) -> Iterator[str]:
    for claim in claims:
        kind = claim[0]
        if kind in ("so", "one"):
            yield claim[1]
            if kind == "one":
                yield claim[2]
        elif kind == "place":
            yield from claim[1]
        elif kind == "count":
            yield from _individuals(claim[1])
        else:
            yield from _individuals([claim[-1]])
            if kind == "says":
                yield claim[1]


@functools.lru_cache(maxsize=8)
def what_is_said(request: str) -> Said | None:
    """The statements of ``request`` and what is asked of them; None where it says nothing that could settle a question. What
    comes back is kept for the next that asks, and is not to be changed."""
    from core.language.english_grammar import parse

    # It takes a statement and a question to have a question that a statement settles.
    if "?" not in request or len(_ENDS_A_SENTENCE.findall(request)) < 2:
        return None
    document = parse(request)
    if document is None:
        return None
    spans = list(_sentences(document))
    text, given = _what_it_gives(spans)
    if not (text.places or text.lists or text.truth or text.opposed):
        return None
    said = Said(places=text.places, ring=text.ring,
                apart=[[_name(_of_a_list(value, about)) for value in values] for about, values in text.lists])
    for at, span in enumerate(spans):
        if text.lists and at not in given:
            _Sentence(_past_its_label(span), text)
    unread: list[tuple[str, list[Any]]] = []
    loose: list[str] = []
    for at, span in enumerate(spans):
        words = span.text.strip()
        if at in given:
            said.premises.append(words)
            continue
        body = _past_its_label(span)
        if not body:
            continue
        items = _Sentence(body, text).items
        if body[-1].text == "?" or len(body) > 1 and body[-2].text == "?":
            if (asked := _questions(items, text)) is not None:
                start = body[0].idx
                said.asked.append(Asked((start, start + len(document.text[start:span.end_char].rstrip())), asked))
            continue
        claim, whole = _one_way_or_another(items, text)
        if claim is None:
            unread.append((words, body))
        else:
            said.claims.append(claim)
            said.premises.append(words)
            if not whole or said.apart and not {one for who in said.apart for one in who}.issuperset(
                    set(_individuals([claim])) - text.by_place.keys()):
                # Whoever this is stands somewhere, and which of those in the lists it is was not read.
                loose.append(words)
    if not said.claims or not said.asked:
        return None
    said.claims.extend(["place", [who], ["at", [there]]] for who, there in text.by_place.items())
    said.unread = [words for words, body in unread if _could_bear_on_it(body, said, text)] + loose
    return said
