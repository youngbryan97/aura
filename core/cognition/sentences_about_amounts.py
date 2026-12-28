"""The clauses of a story about amounts: who has something, what it is, where it is and when."""
from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from typing import Any

import sympy as sp

_PARTS = {"half": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_TIMES = {"twice": 2, "double": 2, "thrice": 3, "triple": 3}
_WHOLE = frozenset({"together", "altogether", "total", "all", "combined", "sum", "overall"})
#: What the grammar needs and a sum does not.
_SMALL = frozenset({"a", "an", "the", "of", "in", "and", "both", "also", "then", "exactly", "his", "her", "their", "its", "my", "our", "some", "that", "to", "for", "just", "only", "now",
                    "there", "up", "each", "is", "are", "was", "were", "be", "do", "does", "did", "'s", "’s", "at", "on", "so", "but", "with", "if", "when", "by"})


class _NotReadError(Exception):
    """A clause with an amount in it that was not read to its end."""


Key = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Measure:
    """A literal tied to its holder, property and unit until the equations show what goes with it."""

    key: Key
    many: Fraction
    written: str
    root: str
    at: int

    def in_units_of(self, other: _Measure) -> sp.Rational:
        from core.engineering.units import rational_unit_scale

        if self.root == other.root:
            return sp.Rational(self.many)
        try:
            scale, dimension = rational_unit_scale(self.root)
            basis, expected = rational_unit_scale(other.root)
        except (ValueError, KeyError) as error:
            raise _NotReadError(f"cannot convert {self.written} to {other.written}") from error
        if dimension != expected:
            raise _NotReadError(f"{self.written} and {other.written} measure different things")
        return sp.Rational(self.many * scale / basis)


@dataclass(slots=True)
class _Story:
    """The amounts spoken of so far: whose and of what, what is said of them, and who was named last."""

    amounts: dict[Key, sp.Symbol] = field(default_factory=dict)
    rules: list[sp.Eq] = field(default_factory=list)
    #: What somebody has after everything that was done, where something was done.
    now: dict[Key, sp.Expr] = field(default_factory=dict)
    #: Whose amount of what something was done to that nothing here can follow: "broke 3 cups", "picked 3 apples".
    unsettled: set[Key] = field(default_factory=set)
    #: What nobody said they had before something came to them.
    unsaid: set[Key] = field(default_factory=set)
    #: How much of one thing goes with each of another: six pens with a box.
    each: dict[Key, sp.Expr] = field(default_factory=dict)
    named: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    subject_bindings: dict[int, str] = field(default_factory=dict)
    described_participants: set[str] = field(default_factory=set)
    whole: Key | None = None
    parts: list[Key] = field(default_factory=list)
    units: dict[str, str] = field(default_factory=dict)
    measures: dict[sp.Symbol, _Measure] = field(default_factory=dict)
    counted: set[str] = field(default_factory=set)
    #: Where and when the amounts were said to be.
    where: set[tuple[str, str]] = field(default_factory=set)
    #: What only makes sense as a whole number: the boxes that are filled.
    whole_numbers: list[sp.Expr] = field(default_factory=list)
    #: The verb of the clause that is being read.
    verb: str = "have"
    #: The amount that was told last, which "twice that" is held against.
    last: _Said | None = None
    #: The days and months something was told of.
    times: set[str] = field(default_factory=set)
    #: Each formal name is tied to a token occurrence in this source.
    formal_amounts: dict[int, sp.Expr] = field(default_factory=dict)
    read_formal_amounts: set[int] = field(default_factory=set)
    formal_rules: list[sp.Equality] = field(default_factory=list)

    def for_question(self) -> _Story:
        """Fork the facts for one question, preserving symbol and equation identity.

        Bindings, referents and changes to an amount belong to this question.
        The containers hold immutable keys, expressions and observations.
        """
        return replace(self, **{
            item.name: value.copy() for item in fields(self)
            if isinstance(value := getattr(self, item.name), (dict, list, set))
        })

    def read_formal_amount(self, word: Any) -> sp.Expr | None:
        if (value := self.formal_amounts.get(word.idx)) is not None:
            self.read_formal_amounts.add(word.idx)
        return value

    def of(self, whose: str, what: str) -> sp.Expr:
        if (found := self._known(whose, what)) is not None:
            return self.amounts[found]
        return self.amounts.setdefault((whose, what), sp.Symbol(f"a{len(self.amounts)}"))

    def _known(self, whose: str, what: str) -> Key | None:
        if (whose, what) in self.amounts:
            return whose, what
        near = [key for key in self.amounts if key[0] == whose and (_one_quality(key[1], what) or not what or not key[1])]
        return near[0] if len(near) == 1 else None

    def measured(self, whose: str, what: str, many: Fraction, word: Any) -> sp.Symbol:
        """Keep each literal separate, including a zero or a difference between two amounts."""
        key = self._known(whose, what) or (whose, what)
        symbol = sp.Symbol(f"m{len(self.measures)}")
        self.measures[symbol] = _Measure(key, many, word.text, word.lemma_, word.i)
        return symbol

    def in_common_units(self, wanted: sp.Expr) -> tuple[sp.Expr, list[sp.Eq], str]:
        """Put connected measurements in the holder's unit, or the first one given for a sum.

        A rope and a film can both be long. Only an equation or a question joining them
        calls for a shared unit. A comparison can introduce its reference before its value.
        """
        if not self.measures:
            return wanted, self.rules, ""
        from sympy.utilities.iterables import connected_components

        terms = [expression.free_symbols for expression in (*self.rules, wanted)]
        edges = [pair for symbols in terms for pair in itertools.pairwise(symbols)]
        values, unit = {}, ""
        for group in connected_components((list(set().union(*terms)), edges)):
            linked = [(symbol, measure) for symbol, measure in self.measures.items() if symbol in group]
            if not linked:
                continue
            chosen = next((one for _, one in linked if self.amounts.get(one.key) == wanted), linked[0][1])
            if wanted.free_symbols.intersection(group):
                unit = chosen.written
            values.update((symbol, one.in_units_of(chosen)) for symbol, one in linked)
        rules = [sp.Eq(rule.lhs.xreplace(values), rule.rhs.xreplace(values), evaluate=False) for rule in self.rules]
        return wanted.xreplace(values), rules, unit

    def has(self, whose: str, what: str) -> sp.Expr:
        """What somebody has of something by now."""
        if (whose, what) in self.unsettled:
            raise _NotReadError(f"what was done to the {what}")
        return self.now.get((whose, what), self.of(whose, what))

    def holder(self, whose: str, what: str) -> str:
        """Whose things are meant by "them": their own where they have any, or else the ones there are, where only one has such."""
        if self._known(whose, what) is not None:
            return whose
        others = {key[0] for key in (*self.amounts, *self.now) if key[1] == what}
        if self.whole == ("", what):
            return ""  # what somebody else took is theirs, and the rest are still there
        if len(others) != 1:
            raise _NotReadError(f"whose {what}")
        return next(iter(others))

    def comes(self, whose: str, what: str, by: sp.Expr) -> None:
        """Somebody has so many more of something, or fewer, than before."""
        if (whose, what) not in self.now and self._known(whose, what) is None and not by.could_extract_minus_sign():
            self.unsaid.add((whose, what))
        self.now[whose, what] = self.has(whose, what) + by

    def say(self, one: sp.Expr, other: sp.Expr) -> None:
        self.rules.append(sp.Eq(one, other, evaluate=False))


@functools.lru_cache(maxsize=1024)
def _qualities(word: str) -> frozenset[str]:
    """What a word of measure is a value of: "old" of age, "long" of length and of duration. A noun is its own."""
    from core.language.what_a_word_names import _nouns, _of_degree

    parts, nouns = _of_degree(), _nouns()
    if not parts or nouns is None:
        return frozenset({word})
    adjectives = parts[0][0]
    return frozenset({word, *(name.replace("_", " ") for sense in adjectives.senses(word) for value in adjectives.points_at(sense, b"=", b"n") for name in nouns.words_at(value))})


def _one_quality(one: str, other: str) -> bool:
    return bool(one and other) and bool(_qualities(one) & _qualities(other))


def _figure(word: Any) -> Fraction | None:
    from core.utils.english_cardinals import read_spoken_integer

    said = word.text.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", said):
        return Fraction(said)
    if found := re.fullmatch(r"(\d+)/(\d+)", said):
        return Fraction(int(found[1]), int(found[2])) if int(found[2]) else None
    if word.pos_ != "NUM":
        return None
    whole = read_spoken_integer(word.lower_)
    return None if whole is None else Fraction(whole)


def _name(words: Sequence[Any]) -> str:
    """What a description is called: its words without the small ones, each by its root."""
    said = [one for one in words if one.pos_ in ("NOUN", "PROPN", "ADJ", "NUM") or one.pos_ == "VERB" and one.dep_ == "amod"]
    return " ".join(one.lemma_.lower() for one in said)


@dataclass(frozen=True, slots=True)
class _Said:
    """An amount as it was said, and of what, where that was said with it."""

    comes_to: sp.Expr
    what: str = ""
    unit: str = ""


def _factor(words: Sequence[Any]) -> tuple[Fraction, int] | None:
    """How many times something, and how many words say it: "twice", "three times", "a third", "three quarters", "half"."""
    lows = [one.lower_ for one in words]
    at = 1 if lows[:1] in (["a"], ["one"]) and len(lows) > 1 and _part(lows[1]) else 0
    if not lows:
        return None
    if lows[at] in _TIMES:
        return Fraction(_TIMES[lows[at]]), at + 1
    if part := _part(lows[at]):
        return Fraction(1, part), at + 1
    number = _figure(words[at])
    if number is None or at + 1 >= len(lows):
        return None
    if lows[at + 1] == "times":
        return number, at + 2
    if part := _part(lows[at + 1]):
        return number / part, at + 2
    if lows[at + 1] in ("percent", "%"):
        return number / 100, at + 2
    if (out := [each for each in lows[at + 1:at + 5] if each not in ("out", "of", "in", "every")]) and "of" not in lows[at + 2:at + 3] + ["of"][:lows[at + 1] == "of"]:
        # "one in five students", "one out of every five"
        far = lows.index(out[0], at + 1)
        if far > at + 1 and lows[at + 1] in ("in", "out") and (whole := _figure(words[far])):
            return number / whole, far + 1
    return None


def _part(word: str) -> int:
    return 2 if word == "halves" else _PARTS.get(word) or _PARTS.get(word.removesuffix("s"), 0)


@dataclass(slots=True)
class _Clause:
    verb: Any
    subject: list[Any]
    after: list[Any]
    asks: bool
    where: set[tuple[str, str]] = field(default_factory=set)

    def __iter__(self) -> Iterator[Any]:
        return iter((*self.subject, self.verb, *self.after))


def _clauses(sentence: Any) -> list[_Clause]:
    """A sentence cut into its clauses, each with the subject it has or goes on with, what is asked last.

    A clause ends where the next one is joined on. Which words belong to it is told by where they stand: the grammar at times hangs the
    second subject on the first object."""
    from core.language.words_of_a_sentence import can_be_done

    words = [one for one in sentence if not one.is_space and (not one.is_punct or one.text in (",", ";", "%"))]
    heads = [one for one in words if one.pos_ in ("VERB", "AUX") and (one.dep_ == "ROOT" or one.dep_ in ("conj", "advcl", "ccomp", "pcomp", "dep") and _carries(one))
             or one.dep_ == "ROOT" and any(child.dep_ == "aux" and child.lemma_ == "do" for child in one.children)]
    heads = [one for one in heads if not (one.dep_ == "advcl" and any(child.dep_ == "mark" and child.lower_ in ("than", "as") for child in one.children))]
    if not heads and not sentence.text.rstrip().endswith("?"):
        # "The copper rod measures 3 meters" can have a noun as its root
        # even though the grammar gives it a subject and a direct object.
        heads = [one for one in words if one.dep_ == "ROOT" and one.pos_ == "NOUN"
                 and {"nsubj", "dobj"} <= {child.dep_ for child in one.children} and can_be_done(one.lemma_.lower())]
    if not heads and not sentence.text.rstrip().endswith("?"):
        # "A printer prints 25 pages", where the grammar takes what is done for a thing: it stands right after what does it.
        heads = [one for before, one in itertools.pairwise(words) if before.pos_ in ("NOUN", "PROPN") and one.pos_ in ("NOUN", "PROPN") and can_be_done(one.lower_)][:1]
    if not heads:
        raise _NotReadError(sentence.text)
    asks, found, start = sentence.text.rstrip().endswith("?"), [], 0
    # A marked subordinate clause in a declaration cannot be promoted
    # to a fact by stripping its connective. Only a question supplies a
    # local scope in which to apply a finite dependent premise.
    if not asks and any(word.dep_ == "mark" and word.head in heads
                        and "Fin" in word.head.morph.get("VerbForm") for word in words):
        raise _NotReadError("a dependent premise without a local question")
    for head, following in zip(heads, [*heads[1:], None], strict=True):
        at = words.index(head)
        stop = len(words)
        if following is not None:
            joins = [place for place in range(at + 1, words.index(following)) if words[place].pos_ == "CCONJ" or words[place].text in (",", ";")]
            if not joins:
                raise _NotReadError(sentence.text)
            stop = joins[-1]
        run = [one for one in words[start:stop] if one.text not in (",", ";")]
        while run and run[0] != head and run[0].pos_ in ("ADP", "SCONJ", "CCONJ", "ADV") and run[0].lower_ in ("after", "if", "when", "and", "but", "then", "so", "later"):
            run = run[1:]
        if any(one.lower_ in ("before", "until", "unless", "while", "or", "either", "no", "none", "nobody", "neither", "never") or one.dep_ == "neg" for one in run):
            raise _NotReadError(sentence.text)
        question = asks and any(one.lower_ in ("how", "what", "which", "find") for one in run)
        found.append(_clause(run, head, question))
        start = stop
    for at, one in enumerate(found):
        if not one.subject and not one.asks:
            near = next((other for other in (*reversed(found[:at]), *found[at + 1:]) if other.subject and not other.asks), None)
            if near is None:
                raise _NotReadError(sentence.text)
            one.subject = near.subject
    if asks and sum(one.asks for one in found) != 1:
        raise _NotReadError("no unique question scope")
    return sorted(found, key=lambda one: one.asks)


def _clause(run: Sequence[Any], head: Any, asks: bool) -> _Clause:
    at = next(place for place, one in enumerate(run) if one == head)
    if asks:
        helps = next((place for place, one in enumerate(run) if one.lemma_ == "do" and one.lower_ != "done"), None)
        if helps is not None and (does := _what_is_done(run[helps + 1:])) is not None:
            head, at = does, run.index(does)
        subject = list(run[helps + 1:at]) if helps is not None else [one for child in head.children if child.dep_ in ("nsubj", "nsubjpass", "expl") for one in child.subtree if one in run]
        return _Clause(head, subject, [one for one in run if one not in subject and one != head and one.lemma_ != "do"], True)
    # "The ratio of cats to dogs" is not a way to the dogs, nor is "one in five".
    kept = ("to",) if any(one.lower_ == "ratio" for one in run[:at]) else ("in",) if _factor(run[:at]) else ()
    before, where = _places([one for one in run[:at] if one.pos_ not in ("AUX", "PART", "SCONJ") or one.lower_ in ("'s", "’s", "to")], kept)
    if any(one.lower_ == "there" for one in before):
        return _Clause(head, [one for one in before if one.lower_ == "there"], [one for one in run if one.i > head.i], False, _in_place(where))
    aside = [one for one in before if one.pos_ == "ADV" and one.lower_ not in _WHOLE]
    return _Clause(head, [one for one in before if one not in aside], [*aside, *(one for one in run[at + 1:] if one.dep_ != "prt" and one.lower_ != "up")], False, _in_place(where))


def _what_is_done(words: Sequence[Any]) -> Any | None:
    """The verb that comes after "does" and whoever does it, though the grammar may take it for a noun: "did Kim pick"."""
    from core.language.words_of_a_sentence import can_be_done

    return next((one for one in words if one.pos_ in ("VERB", "AUX")), None) or next((one for one in reversed(words) if one != words[0] and can_be_done(one.lower_)), None)


def _carries(verb: Any) -> bool:
    """Whether a joined verb tells something of its own: one with something it is done to, or with an amount in it."""
    return any(child.dep_ in ("dobj", "attr", "acomp", "nsubj", "npadvmod", "dep", "prt", "prep") for child in verb.children)


def _in_place(where: dict[str, str]) -> set[tuple[str, str]]:
    return {one for one in where.items() if one[0] in ("in", "on", "at", "during")}


def _places(words: Sequence[Any], but: Sequence[str] = ()) -> tuple[list[Any], dict[str, str]]:
    """``words`` without what says where, when, to whom or from whom, and those phrases by the word they begin with."""
    kept: list[Any] = []
    found: dict[str, str] = {}
    at = 0
    while at < len(words):
        one = words[at]
        stop = at + 1
        if one.lower_ in ("in", "on", "at", "from", "during", "for", "to", "with") and one.lower_ not in but and one.pos_ in ("ADP", "PART", "ADV"):
            while stop < len(words) and words[stop].pos_ in ("DET", "ADJ", "NOUN", "PROPN", "PRON") and words[stop].lower_ not in ("each", "all", "total", "there") and not _part(words[stop].lower_):
                stop += 1
            if stop > at + 1 and (stop == len(words) or words[stop].pos_ not in ("NUM", "SYM") or words[stop - 1].pos_ in ("NOUN", "PROPN", "PRON")):
                found[one.lower_] = _name(words[at + 1:stop])
                at = stop
                continue
        elif one.pos_ in ("NOUN", "PROPN") and _is_a_time(one.lemma_.lower()):
            at += 1
            continue
        kept.append(one)
        at += 1
    return kept, found


@functools.lru_cache(maxsize=256)
def _is_a_time(word: str) -> bool:
    from core.language.what_a_word_names import first_sense_is_a

    return word in ("today", "yesterday") or bool(first_sense_is_a(word, "day_of_the_week", "calendar_month"))


def _group(words: Sequence[Any], story: _Story) -> list[str] | None:
    """Those a subject speaks of, where they are more than one: "Mia and Theo", "they", "the two of them", "their ages"."""
    lows = [one.lower_ for one in words]
    if lows and (lows in (["they"], ["both"], ["we"]) or "them" in lows and not any(_part(low) for low in lows) or lows[0] == "their"):
        sizes = {_figure(word) for word in words if word.pos_ == "NUM"}
        if "both" in lows:
            sizes.add(Fraction(2))
        if sizes and sizes != {len(story.named)}:
            raise _NotReadError("no unique group of that size")
        return story.named[:] if len(story.named) > 1 else None
    if "and" in lows:
        at = lows.index("and")
        names = [_name(words[:at]), _name([one for one in words[at + 1:] if one.lower_ not in _WHOLE])]
        if names[0] == names[1] or lows.count("and") > 1:
            raise _NotReadError("no unique assignment of group members")
        for name in names:
            if name and name not in story.named:
                story.named.append(name)
        return names if all(names) else None
    return None


@functools.lru_cache(maxsize=256)
def _incompatible_description(noun: str, gender: str) -> bool:
    """Check agreement only for an explicit common-noun description.

    Names carry no gender evidence. Only the head of the definition
    and its own modifiers describe the referent, never its relatives.
    """
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    if not nouns or not (senses := nouns.senses(noun)):
        return False
    definition = parse(nouns.definition_at(senses[0]).split(";", 1)[0])
    if not definition or len(tuple(definition.sents)) != 1:
        return False
    root = next(definition.sents).root
    features = {root.lemma_, *(t.lemma_ for t in root.children if t.dep_ == "amod")}
    if any(t.dep_ in ("conj", "neg", "cc") for t in definition):
        return False
    return (gender == "Fem" and "male" in features) or (gender == "Masc" and "female" in features)


def _whose(words: Sequence[Any], story: _Story) -> str:
    lows = [one.lower_ for one in words]
    if lows in (["he"], ["she"], ["it"], ["i"], ["we"], ["you"], ["they"]):
        if lows in (["he"], ["she"], ["it"]) and story.named:
            pronoun = words[0]
            # A subject shared by coordinated predicates is one occurrence.
            if pronoun.idx in story.subject_bindings:
                return story.subject_bindings[pronoun.idx]
            # A recipient or a comparison target is a possible antecedent
            # even if it was never the grammatical subject.
            owners = set(story.named)
            gender = pronoun.morph.get("Gender")
            for who, _ in story.now:
                if who and not (who in story.described_participants and len(gender) == 1
                                and _incompatible_description(who, gender[0])):
                    owners.add(who)
            if len(owners) != 1 or owners != set(story.subjects):
                raise _NotReadError(f"which of {story.named}")
            story.subject_bindings[pronoun.idx] = story.subjects[-1]
            return story.subjects[-1]
        return "i" if lows in (["i"], ["you"]) else story.named[0] if len(story.named) == 1 else lows[0]
    name = _name(words)
    if name and name not in story.named:
        story.named.append(name)
    return name


def _pieces(words: Sequence[Any]) -> list[list[Any]]:
    """What stands after a verb, cut where another amount is joined on: "12 apples on Monday and 15 on Tuesday"."""
    pieces: list[list[Any]] = [[]]
    for at, one in enumerate(words):
        if one.lower_ == "and" and at and (any(_figure(other) is not None for other in words[at + 1:]) or _factor(words[at + 1:]) is not None) and any(_figure(other) is not None for other in pieces[-1]):
            pieces.append([])
        else:
            pieces[-1].append(one)
    return pieces


def _price_for_each(words: Sequence[Any]) -> list[tuple[str, sp.Expr]]:
    """"$9 for adults and $4 for children": each kind that pays, and what one of them pays. Empty where it is not said so."""
    found, run = [], [one for one in words if one.text != "$" and one.lower_ not in ("a", "an", "the")]
    while run:
        if found and (times := _factor(run)) is not None and run[times[1]:times[1] + 1] and run[times[1]].lower_ in ("that", "for"):
            price, run = Fraction(times[0]) * found[-1][1], run[times[1]:]
            run = run if run[0].lower_ == "for" else run[1:]
        else:
            price, run = _figure(run[0]), run[1:]
        if len(run) < 2 or price is None or run[0].lower_ != "for" or run[1].tag_ not in ("NNS", "NN"):
            return []
        found.append((_name(run[1:2]), sp.Rational(price)))
        run = run[2:]
        if run and run[0].lower_ not in ("and", ","):
            return []
        run = run[1:]
    return found


def _so_many_in_each(words: Sequence[Any]) -> tuple[str, str, sp.Expr] | None:
    """"Packs muffins into boxes of 6": what holds them, what is held and how many. Nothing is said of how many there are."""
    at = next((at for at, one in enumerate(words) if one.lower_ in ("in", "into") and one.pos_ == "ADP"), None)
    if at is None or not at or len(words) != at + 4 or words[at + 1].tag_ != "NNS" or words[at + 2].lower_ != "of" or (many := _figure(words[at + 3])) is None:
        return None
    if any(_figure(one) is not None or one.pos_ not in ("NOUN", "ADJ", "DET", "PRON") for one in words[:at]):
        return None
    return _name([words[at + 1]]), _name([one for one in words[:at] if one.pos_ in ("NOUN", "ADJ")]), sp.Rational(many)


def _what_they_are(clause: _Clause, whole: str) -> str:
    """What a clause says some of them are or do: "sparrows", "walk to school"."""
    said = [one for one in clause.after if one.lower_ not in _SMALL and one.lower_ not in ("left",)]
    if clause.verb.lemma_ == "be":
        # "30% of the beans are black" speaks of black beans.
        return f"{_name(said)} {whole}" if whole and said and all(one.pos_ == "ADJ" for one in said) else _name(said)
    return " ".join([clause.verb.lemma_.lower(), *(one.lemma_.lower() for one in said)])


def _times_in(words: Sequence[Any]) -> set[str]:
    return {one.lemma_.lower() for one in words if one.pos_ in ("NOUN", "PROPN") and (one.text[:1].isupper() or one.lower_ in ("today", "yesterday")) and _is_a_time(one.lemma_.lower())}


def _at_another_time(words: Sequence[Any]) -> tuple[list[Any], int]:
    """A question without "in 5 years" or "8 years ago", and how many years on that is. Everybody is so much older by then."""
    for at, one in enumerate(words):
        if one.lemma_.lower() != "year" or not at or (many := _figure(words[at - 1])) is None or many.denominator != 1:
            continue
        begins, ends = at - 1, at + 1
        later = [other.lower_ for other in words[ends:ends + 2]]
        if later[:1] == ["ago"]:
            shift, ends = -int(many), ends + 1
        elif later == ["from", "now"] or later[:1] == ["later"]:
            shift, ends = int(many), ends + (2 if later[0] == "from" else 1)
        elif begins and words[begins - 1].lower_ == "in":
            shift, begins = int(many), begins - 1
        else:
            continue
        return [other for place, other in enumerate(words) if not begins <= place < ends and other.lower_ != "will"], shift
    return list(words), 0
