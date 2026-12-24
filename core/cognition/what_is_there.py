"""Things told by what they are like and where they stand, and what is asked of them: "On the shelf you see a red cup and two blue bowls
in a row. What is the color of the thing furthest from the cup?".

A thing is kept as the words it was told with. A description in a question ("the blue thing to the left of the cup") picks out those it
fits, and it fits only where that is known: a cup told without a color is neither one of the red things nor one of the others, and then
nothing is answered. Which words are colors, shapes or materials is WordNet's to say, and her encyclopedia's where a word has another
meaning there ("fuchsia" is a shrub), so no kind of thing is written here.

A sentence that is not read to its last word leaves the whole of it open.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from core.language.options_offered import Offered, options_offered
from core.language.words_of_a_sentence import Word, names_in, words_of

__all__ = ["Scene", "asked_of_what_is_there"]

_ARTICLES = frozenset({"a", "an", "the", "all", "any", "of", "every", "each"})
#: What a thing may be called whatever it is.
_ANYTHING = frozenset({"thing", "object", "item", "one"})
_ORDINALS = {word: at for at, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
_SIDES = {"left": 0, "right": 1}
_NEXT_TO = frozenset({"directly", "immediately", "just", "right"})
#: More things than this are not told over in a sentence.
_MOST = 400


@dataclass(slots=True)
class Scene:
    """``things`` in the order they were told, each by its words. ``in_a_row`` says that the order is where they stand, from the left."""

    things: list[tuple[str, ...]] = field(default_factory=list)
    in_a_row: bool = False
    place: str = ""
    said: list[str] = field(default_factory=list)
    beside: list[str] = field(default_factory=list)
    answers: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    how: str = "Each thing was kept as it was told, and those the question describes were picked out."


class _OpenError(Exception):
    """What was told does not say, or the words say something that is not read."""


@functools.lru_cache(maxsize=4096)
def _is_a(word: str, sort: str) -> bool:
    from core.knowledge.what_sort_of_thing import titled_as
    from core.language.what_a_word_names import names_a_kind_of

    return word != sort and (names_a_kind_of(word, sort) is True or sort in titled_as(word))


def _count(word: Word) -> int | None:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if word.low.isdigit() and len(word.low) < 4:
        return int(word.low)
    return 1 if word.low in ("a", "an", "another") else two_digit_cardinal(word.text) if word.pos == "NUM" else None


def _named(words: Sequence[Word]) -> tuple[str, ...]:
    return tuple(one.root if one.pos in ("NOUN", "PROPN") else one.low for one in words if one.low not in ("the", "-"))


def _told(words: Sequence[Word], scene: Scene) -> bool:
    """Take the things ``words`` tell of into ``scene``. False where they tell something else, or more."""
    from core.language.what_a_word_names import things_called

    words = [one for one in words if one.low not in (".", "!")]
    colon = next((at for at, one in enumerate(words) if one.low == ":"), None)
    starts = next((at for at, one in enumerate(words) if one.root in ("see", "have", "hold", "contain", "be", "notice", "find") and one.pos in ("VERB", "AUX")), None)
    if starts is None or scene.things:
        return False
    opens, lead = words[:starts], words[starts + 1:colon] if colon is not None else []
    place = [one for one in opens if one.low not in ("on", "in", "at", "the", ",", "there", "i", "you", "we", "my", "your", "here", "can")]
    if len(place) > 2 or any(one.pos not in ("NOUN", "PROPN") for one in place):
        return False
    scene.place = place[-1].root if place else ""
    if lead:
        # "a bunch of items arranged in a row:"
        tail = next((at for at, one in enumerate(lead) if one.root in ("arrange", "stand", "line", "place", "lay", "lie", "set", "put", "sit") and one.pos == "VERB" or one.low == "in"), len(lead))
        heads = [one for one in lead[:tail] if one.low not in _ARTICLES and one.pos == "NOUN"]
        where = [one.low for one in lead[tail:] if one.pos != "VERB" and one.low not in ("in", "a", "an", "up", "from", "to", "the", "on")]
        if not heads or heads[-1].root not in _ANYTHING and len(heads) > 1 or where not in ([], ["row"], ["line"], ["left", "right"], ["row", "left", "right"], ["line", "left", "right"]):
            return False
        scene.in_a_row = bool(where)
    listed = words[(colon if colon is not None else starts) + 1:]
    if colon is None and [one.low for one in listed[-3:]] in (["in", "a", "row"], ["in", "a", "line"]):
        listed, scene.in_a_row = listed[:-3], True
    chunk: list[Word] = []
    for one in (*listed, None):
        if one is not None and one.low not in (",", "and", ";"):
            chunk.append(one)
            continue
        if not chunk:
            continue
        count = _count(chunk[0])
        named = _named(chunk[1:])
        if count is None or not named or chunk[-1].pos not in ("NOUN", "PROPN", "ADJ") and not things_called(named[-1]) or any(
                each.pos not in ("NOUN", "PROPN", "ADJ") and each.low not in ("of", "-") and not each.tag.startswith("VB") for each in chunk[1:]):
            return False
        scene.things += [named] * count
        chunk = []
    return 0 < len(scene.things) <= _MOST


def _fits(thing: tuple[str, ...], word: str) -> bool:
    """Whether the thing is as ``word`` says. Raises where it was not told."""
    from core.language.what_a_word_names import opposites

    if word in thing:
        return True
    for sort in ("color", "shape", "material", "size"):
        if _is_a(word, sort):
            if any(_is_a(one, sort) for one in thing[:-1]):
                return False
            raise _OpenError(word)
    if set(opposites(word) or ()) & set(thing):
        return False
    raise _OpenError(word)


def _is_like(scene: Scene, words: Sequence[Word], among: Sequence[int]) -> list[int]:
    """Those ``among`` which are as ``words`` say: "red", "not red", "neither red nor blue", "red or blue"."""
    said = [one for one in words if one.low not in ("the", "a", "an", ",", "-", "color", "colored")]
    if not said or any(one.pos not in ("ADJ", "NOUN", "PROPN", "VERB") and one.low not in ("not", "n't", "neither", "nor", "or", "either", "and", "non") for one in said):
        raise _OpenError(words)
    denied = said[0].low in ("not", "n't", "neither", "non")
    if any(one.low in ("not", "n't", "neither", "non") for one in said[1:]) or any(one.low == "and" for one in said) or \
            any(one.low == "nor" for one in said) != (said[0].low == "neither"):
        raise _OpenError(words)
    likes = [one.low for one in said if one.low not in ("not", "n't", "neither", "nor", "or", "either", "non")]
    if len(likes) > 1 and not any(one.low in ("or", "nor") for one in said):
        raise _OpenError(words)
    return [at for at in among if any([_fits(scene.things[at], like) for like in likes]) != denied]


def _those(scene: Scene, words: Sequence[Word]) -> list[int]:
    """Which things ``words`` describe: "the red cups", "non-red things to the left of the bowl"."""
    words = [one for one in words if one.low not in (",",)]
    lows = [one.low for one in words]
    everything = list(range(len(scene.things)))
    for at, low in enumerate(lows):
        if at and low in ("that", "which", "who") and at + 1 < len(words) and words[at + 1].root == "be":
            return _is_like(scene, words[at + 2:], _those(scene, words[:at]))
    # Where it stands: beside another, at an end, or so far along.
    for at, low in enumerate(lows):
        if low in ("furthest", "farthest", "closest", "nearest") and at + 1 < len(lows):
            to = at + 1 + (lows[at + 1] in ("from", "to", "away"))
            other, those = _the_one(scene, words[to:]), _those(scene, words[:at]) if at else everything
            apart = {one: abs(one - other) for one in those if one != other}
            pick = (max if low.startswith("f") else min)(apart.values(), default=None)
            _in_order(scene)
            return [one for one, far in apart.items() if far == pick]
        if low in _SIDES and lows[at + 1:at + 2] == ["of"] and at + 2 < len(lows):
            _in_order(scene)
            other = _the_one(scene, words[at + 2:])
            opens = at
            while opens and lows[opens - 1] in ("to", "on", "the"):
                opens -= 1
            beside = bool(opens) and lows[opens - 1] in _NEXT_TO and lows[opens - 1] != low
            those = _those(scene, words[:opens - beside])
            return [one for one in those if (one < other) == (low == "left") and one != other and (not beside or abs(one - other) == 1)]
    whole = " ".join(lows)
    if (end := re.search(r"\b(?:the )?(?:(\w+) )?(?:(left|right) ?-? ?most|(?:from|on|at) the (left|right)(?: end)?)\b", whole)) is not None:
        _in_order(scene)
        nth = _ORDINALS.get(end[1] or "first")
        rest = [one for one in words if one.low not in (end[1], "left", "right", "most", "-", "leftmost", "rightmost", "left-most", "right-most", "from", "on", "at", "end", "the")]
        if end[1] and nth is None:
            rest, nth = [one for one in words if one.low == end[1]] + rest, 0
        those = _those(scene, rest) if rest else everything
        side = end[2] or end[3]
        if nth is None or nth >= len(those):
            raise _OpenError(whole)
        return [those[nth] if side == "left" else those[-1 - nth]]
    return _called(scene, [one for one in words if one.low not in _ARTICLES or one.low == "of"])


def _called(scene: Scene, words: Sequence[Word]) -> list[int]:
    """The things of which every word of a plain description is so: "red cups", "non-red things"."""
    while words and words[0].low == "of":
        words = words[1:]
    if not words:
        raise _OpenError(words)
    *likes, head = words
    everything = range(len(scene.things))
    if head.root in _ANYTHING:
        those = list(everything)
    else:
        of = _named(words)
        # "The toy" is the cat toy, and "the cat toy" is too.
        those = [at for at in everything if scene.things[at][-1] == of[-1]]
        if not those:
            return _is_like(scene, words, list(everything)) if not likes and head.pos == "ADJ" else _none_called(scene, head)
        if "of" in of:
            opens = of.index("of") - 1
            return [at for at in those if scene.things[at][-len(of[opens:]):] == of[opens:]] if opens <= 0 else _is_like(
                scene, words[:opens], [at for at in those if scene.things[at][-len(of[opens:]):] == of[opens:]])
    denied = False
    for like in likes:
        if like.low in ("non", "-"):
            denied |= like.low == "non"
            continue
        low = like.low.removeprefix("non-")
        denied |= low != like.low
        name = like.root if like.pos in ("NOUN", "PROPN") else low
        if not denied and any(name in scene.things[at] for at in those) and not any(_is_a(name, sort) for sort in ("color", "shape", "material", "size")):
            those = [at for at in those if name in scene.things[at]]
        else:
            those = [at for at in those if _fits(scene.things[at], low) != denied]
        denied = False
    return those


def _none_called(scene: Scene, head: Word) -> list[int]:
    """None of them, where none could be: a cup is no bowl. Raises where one of them may be of that kind."""
    from core.language.what_a_word_names import names_a_kind_of

    if head.pos != "NOUN" or any(names_a_kind_of(thing[-1], head.root) is not False for thing in scene.things):
        raise _OpenError(head)
    return []


def _the_one(scene: Scene, words: Sequence[Word]) -> int:
    those = _those(scene, words)
    if len(those) != 1:
        raise _OpenError(words)
    return those[0]


def _in_order(scene: Scene) -> None:
    if not scene.in_a_row:
        raise _OpenError("where they stand")


def _without_the_place(words: Sequence[Word], scene: Scene) -> list[Word]:
    """``words`` without where all of it is, and without who sees it: "on the table", "do you see", "are there"."""
    kept = list(words)
    for at in range(len(kept) - 1, 0, -1):
        if at < len(kept) and (kept[at].low == "it" or scene.place and kept[at].root == scene.place):
            opens = at
            while opens and kept[opens - 1].low in ("the", "from", "on", "in", "off", "at"):
                opens -= 1
            if opens < at:
                del kept[opens:at + 1]
    lows = [one.low for one in kept]
    for said in (["do", "you", "see"], ["do", "i", "see"], ["can", "you", "see"], ["are", "there"], ["is", "there"], ["in", "total"], ["altogether"]):
        for at in range(len(lows) - len(said) + 1):
            if lows[at:at + len(said)] == said:
                del kept[at:at + len(said)]
                break
        lows = [one.low for one in kept]
    return kept


def _answered(words: Sequence[Word], scene: Scene) -> str | int | bool:
    """What a question comes to: a word, a count, or whether it is so. Raises where it is left open."""
    words = _without_the_place([one for one in words if one.low not in ("?", ".")], scene)
    lows = [one.low for one in words]
    gone: list[int] = []
    if lows[:1] == ["if"] and "," in lows:
        cut = lows.index(",")
        verb = next((at for at, one in enumerate(words[:cut]) if one.pos == "VERB"), 0)
        of = verb + 1 + (lows[verb + 1:verb + 2] in (["away"], ["off"], ["out"]))
        if lows[1:verb] not in (["i"], ["you"], ["we"]) or not _takes_away(words[verb].root) or lows[of:of + 1] != ["all"]:
            raise _OpenError(lows)
        gone, words, lows = _those(scene, words[of:cut]), words[cut + 1:], lows[cut + 1:]
    if lows[:2] == ["how", "many"]:
        rest = words[2:]
        verb = next((at for at, one in enumerate(rest) if one.pos in ("AUX", "VERB") and one.root in ("be", "remain", "stay")), len(rest))
        those = _those(scene, rest[:verb])
        after = [one for one in rest[verb + 1:] if one.low not in ("left", "remaining", "there")] if gone or rest[verb:] and rest[verb].root != "be" else list(rest[verb + 1:])
        if after:
            those = _where_or_like(scene, after, those)
        return len(set(those) - set(gone))
    if gone:
        raise _OpenError(lows)
    if lows[:1] in (["what"], ["which"]):
        if len(words) > 3 and words[2].root == "be":
            sort, of = words[1].root, words[3:]
        elif len(words) > 5 and words[1].root == "be" and lows[4] == "of":
            sort, of = words[3].root, words[5:]
        else:
            raise _OpenError(lows)
        sort = {"colour": "color"}.get(sort, sort)
        those = {tuple(one for one in scene.things[at][:-1] if _is_a(one, sort)) for at in _those(scene, of)}
        if len(those) != 1 or len(said := those.pop()) != 1:
            raise _OpenError(lows)
        return said[0]
    if words and words[0].root == "be":
        for cut in range(len(words) - 1, 1, -1):
            try:
                one = _the_one(scene, words[1:cut])
                return bool(_is_like(scene, words[cut:], [one]))
            except _OpenError:
                continue
    raise _OpenError(lows)


def _where_or_like(scene: Scene, after: Sequence[Word], those: Sequence[int]) -> list[int]:
    if any(one.low in _SIDES or one.low in ("furthest", "closest", "nearest", "farthest") for one in after):
        thing = Word("things", "thing", "NOUN", "NNS", "things", after[0].start)
        return [at for at in _those(scene, (thing, *after)) if at in set(those)]
    return _is_like(scene, after, those)


@functools.lru_cache(maxsize=512)
def _takes_away(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, remove=0, take=1))


def _put(came: str | int | bool, offered: Offered | None) -> str:
    """The answer in words, by the option that says it where there are options. "" where none does."""
    from core.voice.duplex.spoken_form import two_digit_cardinal

    said = {True: "Yes", False: "No"}[came] if isinstance(came, bool) else str(came).capitalize()
    if offered is None:
        return f"{said}."
    if isinstance(came, int) and not isinstance(came, bool):
        found = [one for one in offered.options if one.says.strip(" .") == str(came) or two_digit_cardinal(one.says.strip(" .")) == came]
        option = found[0] if len(found) == 1 else None
    else:
        option = offered.that_says(said)
    return "" if option is None else f"({option.label}) {option.says.rstrip(' .')}."


@functools.lru_cache(maxsize=8)
def asked_of_what_is_there(text: str) -> Scene | None:
    """What ``text`` tells of and the answers to what it asks, where every sentence of it was read. What comes back is kept for the next
    that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    whole, offered = text, options_offered(text)
    if "?" not in text or not re.search(r"\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+) [\w-]+", text, re.IGNORECASE):
        return None
    if offered is not None:
        text = f"{text[:offered.span[0]]}{' ' * (offered.span[1] - offered.span[0])}{text[offered.span[1]:]}"
    document = parse(text)
    if document is None:
        return None
    scene, names = Scene(), names_in(document)
    roots = _roots(document)
    asked: list[tuple[Word, ...]] = []
    for span in sentences_by_their_marks(document):
        body = [one for one in span if not one.is_space]
        if not any(one.is_alpha for one in body):
            continue
        words = words_of(body, roots, names)
        if any(one.text == "?" for one in body[-3:]):
            asked.append(words)
        elif not _told(words, scene):
            return None
        else:
            scene.said.append(whole[span.start_char:span.end_char].strip())
    if not scene.things:
        return None
    for words in asked:
        try:
            put = _put(_answered(words, scene), offered)
        except _OpenError:
            return None
        if not put:
            return None
        scene.answers.append(((words[0].start, words[-1].stop), put))
    if offered is not None:
        scene.beside.append(whole[slice(*offered.span)].strip())
    return scene if scene.answers else None


def _roots(document: Collection[object]) -> dict[str, str]:
    """One root for each word: what a word is as a noun, wherever it is one anywhere in the text."""
    roots: dict[str, str] = {}
    for one in document:
        if one.pos_ in ("NOUN", "PROPN"):
            roots[one.lower_] = one.lemma_.lower()
    return roots
