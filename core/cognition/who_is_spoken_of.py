"""Who a text speaks of: each of its sentences with the words gathered into descriptions of individuals.

An individual is known by its description: a name, "the baker", "the person who owns the kite". What the whole text gives its
sentences comes first: the word for what it is about, its lists ("Everyone drinks a different drink: tea, milk, cocoa"), how many
places there are, and what excludes what. core/cognition/what_follows_from_it.py reads from these what is said of them.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = ["ASKS", "SAID_OF_IT", "WAY", "Item", "Key", "Sentence", "Text", "name_of", "of_a_list", "past_its_label",
           "sentences_by_their_marks", "what_it_gives"]

Key = frozenset[str]
#: Which way an order runs: -1 is nearer its start.
WAY = {"left": -1, "before": -1, "ahead": -1, "earlier": -1, "right": 1, "after": 1, "behind": 1, "later": 1}
_EVERY = frozenset({"each", "every", "everyone", "everybody"})
#: English opens a yes-or-no question with one of these. The grammar has taken "Do" before a name for part of the name.
ASKS = frozenset({"am", "is", "are", "was", "were", "do", "does", "did", "has", "have", "had", "can", "could", "will", "would",
                   "shall", "should", "may", "might", "must"})
_ENDS_IT = frozenset({".", "?", "!"})
_HOW_MANY = frozenset({"all", "both", "each", "none", "neither"})
_AN_ORDER = frozenset({"row", "line", "queue"})
_A_RING = frozenset({"circle", "ring", "round", "circular"})
_OPENS_A_CLAUSE = frozenset({"who", "that", "which", "whose"})
SAID_OF_IT = frozenset({"NOUN", "PROPN", "ADJ", "NUM", "VERB"})
_MADE_OF = frozenset({"NOUN", "PROPN", "ADJ", "NUM"})


@dataclass(frozen=True, slots=True)
class Item:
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
class Text:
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


def name_of(key: Key) -> str:
    return " ".join(sorted(key))


def _by_its_place(key: Key, text: Text) -> int | None:
    """The place that "the 6th position" or "the third seat" describes, counted from 0."""
    from core.reasoning.positional_constraints import _ORDINALS

    if len(key) != 2 or not key & text.place_word:
        return None
    word, = key - text.place_word
    if word in _ORDINALS:
        return _ORDINALS.index(word)
    counted = re.fullmatch(r"(\d+)(?:st|nd|rd|th)", word)
    return int(counted[1]) - 1 if counted else None


def of_a_list(value: str, about: frozenset[str]) -> Key:
    """A value of a list, by what the list is of too: skiing the hobby and skiing the sport are two descriptions."""
    return frozenset({f"{value.lower()} of {' '.join(sorted(about))}"})


def _said_of(tokens: Sequence[Any]) -> Key:
    return frozenset(one.lemma_.lower() for one in tokens if one.pos_ in SAID_OF_IT)


class Sentence:
    """One sentence, its words gathered into descriptions, read by descent."""

    def __init__(self, tokens: Sequence[Any], text: Text) -> None:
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

    def _description(self, at: int) -> tuple[int, Item] | None:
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
                if stop > after and not any(one.lemma_.lower() in WAY or one.lemma_.lower() in ("end", "middle") for one in more):
                    return stop, self._individual(begins, [*words, *more], named)
        return at, self._individual(begins, words, values)

    def _individual(self, begins: Any, words: Sequence[Any], values: Sequence[str]) -> Item:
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
            keys = [of_a_list(value, about) for about in (fits or of)]
            return Item(begins, keys[0], value, tuple(keys[1:]))
        told -= self.text.kind if told - self.text.kind else frozenset()
        key = told | {value.lower() for value in values}
        if self.text.places and (there := _by_its_place(key, self.text)) is not None:
            self.text.by_place[name_of(key)] = there
        return Item(begins, key)

    def _gathered(self) -> list[Item]:
        items: list[Item] = []
        at = 0
        while at < len(self.tokens):
            token = self.tokens[at]
            if at == 0 and token.lower_ in ASKS and self.tokens[-1].text == "?":
                items.append(Item(token))
                at += 1
                continue
            starts = at in self.listed or token.text in self.text.names or token.pos_ in ("NOUN", "PROPN", "ADJ") or (
                token.lower_ in ("the", "a", "an") and at + 1 < len(self.tokens))
            alone = frozenset({self.text.root(token)}) in self.text.opposed
            order = token.lemma_.lower() in WAY or token.lower_ in ("the",) and at + 1 < len(self.tokens) and (
                self.tokens[at + 1].lemma_.lower() in {*WAY, "end", "truth", "middle", "far", "leftmost", "rightmost"})
            gathered = self._description(at) if starts and not alone and not order and token.lemma_.lower() not in (
                "next", "truth", "end", "middle", "opposite", "adjacent", "same", "other", "different", "order", *_HOW_MANY) else None
            if gathered is None:
                items.append(Item(token))
                at += 1
            else:
                stop, item = gathered
                last = self.tokens[stop - 1]
                items.append(replace(item, words=token.doc.text[token.idx:last.idx + len(last.text)]))
                at = stop
        return items


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


# ── what the text gives them all ─────────────────────────────────────────────


def _names(sentences: Sequence[Any]) -> Iterator[str]:
    """Words that name somebody: the grammar says so, or they have a capital where no sentence or quotation begins."""
    for sentence in sentences:
        words = [one for one in sentence if not one.is_space]
        for at, one in enumerate(words):
            begins = at == 0 or words[at - 1].is_punct and words[at - 1].text != ","
            if one.text.istitle() and one.is_alpha and len(one.text) > 1 and (one.pos_ == "PROPN" or not begins):
                yield one.text


def what_it_gives(sentences: Sequence[Any]) -> tuple[Text, set[int]]:
    """The lists, the places, the word for what the text is about and what excludes what; and the sentences that gave them."""
    from core.cognition.how_much_is_allowed import number_said

    text = Text()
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
                about = frozenset(one.lemma_.lower() for one in tokens[:colon] if one.pos_ in SAID_OF_IT and one.lower_ != "different")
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
            one = frozenset(text.root(word) for word in tokens[low.index("either") + 1:cut] if word.pos_ in SAID_OF_IT and word.lemma_ != "be")
            other = frozenset(text.root(word) for word in tokens[cut + 1:] if word.pos_ in SAID_OF_IT and word.lemma_ != "be")
            if one and other and one != other:
                text.opposed[one], text.opposed[other] = other, one
                text.truth = next((said for said in (one, other) if "truth" in said), text.truth)
                used.add(at)
    return text, used


def sentences_by_their_marks(document: Any) -> Iterator[Any]:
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


def past_its_label(sentence: Any) -> list[Any]:
    """The words of ``sentence`` after "Clue 3:" or "Question:", which say what it is and nothing in it."""
    words = [one for one in sentence if not one.is_space]
    colon = next((place for place, one in enumerate(words[:4]) if one.text == ":"), None)
    return words if colon is None or any(one.pos_ in ("VERB", "AUX") for one in words[:colon]) else words[colon + 1:]
