"""What a sentence says of the places of things in a line: next to, between, at an end, second from the left, older than."""
from __future__ import annotations

import functools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

# The words of place are few and closed, as the small words of a grammar are. Each is an axis and which way along it.
_OF = {"left": ("side", -1), "right": ("side", 1), "front": ("order", -1), "top": ("height", -1), "ahead": ("order", -1), "back": ("order", 1), "bottom": ("height", 1)}
_BY = {"above": ("height", -1), "over": ("height", -1), "below": ("height", 1), "under": ("height", 1), "beneath": ("height", 1), "underneath": ("height", 1),
       "behind": ("order", 1), "before": ("order", -1), "after": ("order", 1)}
_ENDS = {"left": ("side", -1), "leftmost": ("side", -1), "right": ("side", 1), "rightmost": ("side", 1), "top": ("height", -1), "topmost": ("height", -1),
         "bottom": ("height", 1), "front": ("order", -1), "back": ("order", 1), "first": ("order", -1), "last": ("order", 1)}
_IN_TIME = {"early": -1, "late": 1}
_NEXT = frozenset({"directly", "immediately", "just", "right", "straight"})
#: A verb of measuring and the word for having much of what it measures.
_MUCH_OF = {"cost": "expensive", "weigh": "heavy"}
Places = dict[str, int]


@dataclass(frozen=True, slots=True)
class _Tie:
    """What a run of words says of one: ``of(name, name of the other…)`` over places, on which axis or by which quality."""

    axis: str
    way: int
    others: tuple[str, ...] = ()
    #: "beside", "between", "from the end", "in the middle", "at an end", or "" for merely on that side of the other.
    says: str = ""
    far: int = 0

    def holds(self, name: str, way: int, places: Places, many: int) -> bool:
        at = places[name]
        if self.says == "from the end":
            return at == (self.far if way < 0 else many + 1 - self.far)
        if self.says == "in the middle":
            return 2 * at == many + 1
        if self.says == "at an end":
            return at in (1, many)
        if self.says == "between":
            one, other = sorted(places[each] for each in self.others)
            return one < at < other and (not self.far or other - one == 2)
        if self.says == "beside":
            return all(abs(at - places[each]) == 1 for each in self.others)
        gaps = [(at - places[each]) * way for each in self.others]
        return all(gap > 0 and (not self.far or gap == self.far) for gap in gaps)


@dataclass(slots=True)
class _Line:
    names: dict[str, str] = field(default_factory=dict)
    proper: set[str] = field(default_factory=set)
    told: list[tuple[str, _Tie, bool]] = field(default_factory=list)
    many: set[int] = field(default_factory=set)
    axes: set[str] = field(default_factory=set)
    #: The words for more and less that were used, which have to be ends of one quality.
    qualities: set[str] = field(default_factory=set)
    #: Those something else is told of, who may have a place that was not read.
    spoken_of: set[str] = field(default_factory=set)


def _phrase(words: Sequence[Any], at: int, line: _Line, *, keep: bool = True) -> tuple[str, int] | None:
    """The one that is named from ``at`` on, and where its name ends: "Ana", "the red book", "the blue one"."""
    start = at
    while at < len(words) and (words[at].pos_ == "DET" or words[at].tag_ in ("PRP$", "PDT") or words[at].lower_ == "both") and words[at].lower_ not in ("each", "all", "every", "no"):
        at += 1
    ends = at
    while ends < len(words) and (words[ends].pos_ in ("ADJ", "NOUN", "PROPN") and (words[ends].tag_ not in ("JJR", "JJS") or ends + 1 < len(words) and words[ends + 1].tag_ == "NN") or words[ends].lower_ in ("one", "ones") or words[ends].tag_ in ("VBN", "VBG") and ends + 1 < len(words) and words[ends + 1].tag_ == "NN"):
        ends += 1
    run = words[at:ends]
    if not run or words[at].tag_ == "PRP" or run[-1].pos_ == "ADJ" or run[-1].tag_ in ("NNS", "NNPS"):
        return None
    proper = run[-1].pos_ == "PROPN" and at == start
    if not proper and start == at:
        return None  # "in line", "at school"
    name = " ".join(one.text for one in run) if proper else " ".join(one.lemma_.lower() for one in (run[:-1] or run))
    if keep:
        said = " ".join(one.text for one in words[start:ends] if one.lower_ != "both")
        if name not in line.names or line.names[name].endswith((" one", " ones")):
            line.names[name] = said
        if proper:
            line.proper.add(name)
    return name, ends


def _others(words: Sequence[Any], at: int, line: _Line, *, of_a_verb: bool = False) -> tuple[str, ...]:
    """Those that are named from ``at`` on, joined by "and". With ``of_a_verb`` they are who a sentence is about, and its verb comes after
    the last of them: "Ann, Bo and Cy sat down"."""
    found = []
    while (one := _phrase(words, at, line)) is not None:
        found.append(one[0])
        at = one[1]
        if at < len(words) and words[at].lower_ == "or":
            return ()
        if at >= len(words) or words[at].lower_ != "and" and words[at].text != ",":
            break
        at += 1 + (at + 1 < len(words) and words[at].text == "," and words[at + 1].lower_ == "and")
        if (then := _phrase(words, at, line, keep=False)) is None or not of_a_verb and then[1] < len(words) and words[then[1]].pos_ in ("VERB", "AUX"):
            break  # "older than Sue, and Sue is older than Raj"
    return tuple(found)


def _place_said(word: Any) -> int:
    """Which one an ordinal says: "second" is 2. 0 for any other word."""
    from core.utils.english_cardinals import read_spoken_ordinal

    return (1 if word.lower_ in ("first", "last") else read_spoken_ordinal(word.lower_) or 0) if word.pos_ in ("ADJ", "ADV", "NOUN", "NUM") else 0


def _number(word: Any) -> int:
    from core.utils.english_cardinals import read_spoken_integer

    if word.text.isdigit():
        return int(word.text)
    return (read_spoken_integer(word.lower_) or 0) if word.pos_ == "NUM" and word.lower_ != "one" else 0


@functools.lru_cache(maxsize=512)
def _root(said: str, lemma: str) -> str:
    """The plain form of "older" and "oldest", also where the grammar took the word for something else."""
    from core.language.what_a_word_measures import measures

    if lemma in _IN_TIME or lemma != said and measures(lemma):
        return lemma
    stem = said.removesuffix("est") if said.endswith("est") else said.removesuffix("er")
    forms = [stem, f"{stem}e", stem[:-1], f"{stem[:-1]}y"] if stem != said else []
    return next((form for form in forms if len(form) > 2 and (form in _IN_TIME or measures(form))), lemma)


def _measured(adjective: Any, line: _Line, much: int) -> tuple[str, int]:
    """The axis and the way of a word that has more and less: a time where it is one, a quality otherwise."""
    root = _MUCH_OF.get(adjective.lemma_.lower()) or _root(adjective.lower_, adjective.lemma_.lower())
    if root in _IN_TIME:
        return "order", _IN_TIME[root] * much
    line.qualities.add(root)
    return root, -much


def _ties(words: Sequence[Any], line: _Line) -> Iterator[tuple[Any, _Tie | None]]:  # noqa: PLR0912
    """Every place that is said in ``words``, and the word it hangs on. None for one that was not read: "before him"."""
    lows = [one.lower_ for one in words]
    for at, one in enumerate(words):
        low, then = one.lower_, lows[at + 1:at + 2]
        close = any(word in _NEXT for word in lows[max(0, at - 4):at]) and low not in _NEXT or low in _NEXT and False
        away = next((many for word in words[max(0, at - 4):at] if (many := _number(word)) and lows[word.i - words[0].i + 1:word.i - words[0].i + 2] != ["years"]), 0)
        steps = any(word in ("place", "places", "seat", "seats", "spot", "spots", "position", "positions") for word in lows[max(0, at - 4):at])
        far = away if away and steps else 1 if close else 0
        if low in _OF and then == ["of"]:
            axis, way = _OF[low]
            if low == "right" and lows[at - 1:at] == ["the"] or low != "right" or at and lows[at - 1] not in ("the",):
                far = far if low != "right" or any(word in _NEXT - {"right"} for word in lows[max(0, at - 4):at]) or steps else 0
            others = _others(words, at + 2, line)
            yield one, _Tie(axis, way, others, "", far) if others else None
        elif low in _BY and one.pos_ in ("ADP", "SCONJ", "ADV"):
            others = _others(words, at + 1, line)
            yield one, _Tie(*_BY[low], others, "", far) if others else None
        elif low == "next" and then == ["to"] or low == "adjacent" and then == ["to"] or low == "beside":
            others = _others(words, at + 1 + (low != "beside"), line)
            yield one, _Tie("", 0, others, "beside") if others else None
        elif low == "between":
            others = _others(words, at + 1, line)
            yield one, _Tie("", 0, others, "between", far) if len(others) == 2 else None
        elif one.tag_ in ("JJR", "RBR") or one.pos_ in ("ADJ", "ADV") and (then == ["than"] or lows[at - 1:at] in (["more"], ["less"])):
            than = next((place for place in range(at + 1, min(at + 3, len(lows))) if lows[place] == "than"), None)
            does = next((word for word in (one, *one.ancestors) if word.pos_ == "VERB"), one)
            if low in ("more", "less") and (then != ["than"] or does.lemma_ not in _MUCH_OF):
                continue
            if than is not None and not (others := _others(words, than + 1, line)):
                yield one, None
            elif than is not None:
                axis, way = _measured(does if low in ("more", "less") else one, line, -1 if "less" in (low, *lows[at - 1:at]) else 1)
                yield one, _Tie(axis, way, others)
        elif one.pos_ == "ADJ" and lows[at - 1:at] in (["as"], ["so"]) and then == ["as"] and (others := _others(words, at + 2, line)):
            if any(child.dep_ == "neg" for child in (*one.children, *one.head.children)):
                axis, way = _measured(one, line, -1)
                yield one, _Tie(axis, way, others, "as much")
        else:
            yield from _at_an_end(words, lows, at, line)


def _at_an_end(words: Sequence[Any], lows: Sequence[str], at: int, line: _Line) -> Iterator[tuple[Any, _Tie]]:
    """"The tallest", "second from the left", "in the middle", "finished last", "at the far right"."""
    one, low, before = words[at], lows[at], lows[max(0, at - 1):at]
    nth = _place_said(words[at - 1]) if at else 0
    if one.tag_ in ("JJS", "RBS") and low not in ("most", "least") or one.pos_ in ("ADJ", "ADV") and before in (["most"], ["least"]):
        axis, way = _measured(one, line, -1 if before == ["least"] else 1)
        nth = _place_said(words[at - 2]) if before in (["most"], ["least"]) and at > 1 else nth
        yield one, _Tie(axis, way, (), "from the end", nth or 1)
    elif low in ("most", "least") and one.head.lemma_ in _MUCH_OF:
        axis, way = _measured(one.head, line, -1 if low == "least" else 1)
        yield one, _Tie(axis, way, (), "from the end", 1)
    elif low == "middle" or low == "center":
        yield one, _Tie("", 0, (), "in the middle")
    elif low == "end" and before in (["an"], ["one"], ["either"]):
        yield one, _Tie("", 0, (), "at an end")
    elif low in ("leftmost", "rightmost", "topmost") or low in ("left", "right", "top", "bottom", "front", "back") and before in (["the"], ["far"], ["very"]) and lows[at + 1:at + 2] != ["of"]:
        # "Second from the left" counts from there, and so does "the second book from the left".
        said = next((place for word in words[max(0, at - 5):at] if (place := _place_said(word))), 0) if "from" in lows[max(0, at - 3):at] else 1
        if said and not (low in ("left", "right") and before == ["the"] and "from" not in lows[max(0, at - 3):at] and lows[at + 1:at + 2] not in (["end"], ["side"], ["?"], ["."], [])):
            yield one, _Tie(*_ENDS[low], (), "from the end", said)
    elif (said := _place_said(one)) and "from" not in lows[at + 1:at + 4] and not (at + 1 < len(words) and (words[at + 1].tag_ == "JJS" or lows[at + 1] in ("most", "least", "place", "to") and (words[at + 1].lower_ == "to" or words[at + 1].lower_ in ("most", "least")))):
        yield one, _Tie("order", 1 if low == "last" else -1, (), "from the end", said)
