"""Which of several kinds a thing is one of, by WordNet and by how its name is built; it says so where it cannot tell.

A garter snake is an animal, a "ford edge car" is a car by its last word, and a violin is no fruit. "Bass" is a fish and an
instrument, so between those two it is left open. So is a word WordNet does not have, and one it has only in a sense nobody could own
("conga", the dance). A name can also undo its last word: a rubber duck, a toy car and a stuffed bear are not what they are called.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence

from core.language.what_a_word_names import (
    first_sense_is_a,
    is_a,
    is_eaten_as_its,
    leaves_it_the_kind_it_was,
    names_a_kind_of,
    one_of_them,
    nearest_among,
    only_of_the_mind,
    said_to_be,
    straight_above,
    things_called,
    whole_names_ending_in,
)

__all__ = ["NEITHER", "CannotTellError", "the_one_it_is", "the_one_beside", "two_run_together"]

#: What ``the_one_it_is`` gives for a thing that is known and is none of the kinds.
NEITHER = -1


class CannotTellError(ValueError):
    """Nothing here settles whether the thing is of one of the kinds. ``unknown`` where WordNet lacks the word, or perhaps the sense
    meant; ``doubtful`` where it has a sense that is of a kind and a more usual one that is not. Something else may know either."""

    def __init__(self, thing: str, *, unknown: bool = False, doubtful: bool = False) -> None:
        super().__init__(thing)
        self.unknown, self.doubtful = unknown, doubtful


def _undone_by(word: str, *, living: bool) -> bool:
    """Whether a word before the name makes the thing something else: a toy, a likeness, or a living thing's shape in some material."""
    if leaves_it_the_kind_it_was(word) is False or any(names_a_kind_of(word, like) for like in ("plaything", "imitation", "replica")):
        return True
    # "Stuffed", "carved": what was done to it is what it is now.
    made = word.endswith("ed") and any(only_of_the_mind(verb) is not None for verb in (word[:-1], word[:-2]))
    of_it = word[:-2] if word.endswith("en") and len(word) > 5 else word
    return living and (made or first_sense_is_a(of_it, "material", "food", "fabric") is True)


@functools.lru_cache(maxsize=4096)
def the_one_it_is(thing: str, kinds: tuple[tuple[str, ...], ...]) -> int:
    """Where in ``kinds`` the one that ``thing`` belongs to stands, or ``NEITHER``. A kind is given by its names, any of which will do."""
    words = thing.lower().split()
    literal = [at for at, kind in enumerate(kinds) if any(_same(words[-1], name) for name in kind)]
    if len(literal) == 1:
        # With a word nobody has a meaning for, a maker's, the others before it are part of the name: "subaru outback cars".
        if all(one_of_them(word) or leaves_it_the_kind_it_was(word) is not None for word in words[:-1]) and any(
                _undone_by(word, living=False) for word in words[:-1]):
            raise CannotTellError(thing)
        return literal[0]
    names = [[one for name in kind if (one := one_of_them(name))] for kind in kinds]
    if not all(names):
        raise CannotTellError("a kind that is not known")
    start, name = next(((at, one) for at in range(len(words)) if (one := one_of_them(" ".join(words[at:])))), (0, ""))
    if not name:
        return _built_of(words[-1], names)
    if start and names_a_kind_of(name, "plant_part") and names_a_kind_of(grows := one_of_them(words[start - 1]) or "", "plant"):
        # A head of lettuce is no head of cattle. It is a lettuce where that is how one is eaten, and an apple's core is no apple.
        if is_eaten_as_its(grows, name):
            return the_one_it_is(" ".join((*words[:start - 1], grows)), kinds)
        raise CannotTellError(thing, unknown=True)
    kind_of = [next((at for at, kind in enumerate(names) if any(is_a(sense, one) for one in kind)), NEITHER) for sense in things_called(name)]
    ours = set(kind_of) - {NEITHER}
    if not ours:
        # "Sruti" is not a word here, so "box" alone says what it is, and a squeeze box is an instrument.
        if start and one_of_them(words[start - 1]) is None and leaves_it_the_kind_it_was(words[start - 1]) is None and any(
                _with_a_sense_in(whole, names) for whole in whole_names_ending_in(name.split()[-1])):
            raise CannotTellError(thing, unknown=True)
        if not kind_of or _could_yet_be_one(name, names):
            # A chardonnay grape is a vine to WordNet, and a grape to whoever has eleven of them.
            if " " in name and names_a_kind_of(name, "plant") and names_a_kind_of(name.split()[-1], "plant_part"):
                return the_one_it_is(name.split()[-1], kinds)
            if start and (at := _by_the_word_before(words[start - 1], name, names)) is not None:
                return at
            raise CannotTellError(thing, unknown=True)
        return NEITHER
    # The sense most often met is the one meant: a drum is an instrument before it is a fish. An onion is a bulb, a plant and a
    # vegetable, and is one thing all the while, so the plant and its parts do not stand against what is eaten of it.
    met = next(at for at, one in enumerate(kind_of) if one != NEITHER)
    if met and not (is_a(things_called(name)[met], "produce") and all(
            is_a(one, "plant") or is_a(one, "plant_part") for one in things_called(name)[:met])):
        raise CannotTellError(thing, doubtful=True)
    living = any(names_a_kind_of(one, "organism") or names_a_kind_of(one, "plant_part") for one in names[kind_of[met]])
    if any(_undone_by(word, living=living) for word in words[:start]):
        raise CannotTellError(thing, unknown=True)
    return kind_of[met]


def the_one_beside(thing: str, kinds: tuple[tuple[str, ...], ...], beside: Sequence[str]) -> int:
    """Where in ``kinds`` a thing belongs whose name means more than one, by the meaning nearest to what it is named beside."""
    words = thing.lower().split()
    name = next((one for at in range(len(words)) if (one := one_of_them(" ".join(words[at:])))), "")
    others = [found for other in beside if (found := one_of_them(other) or one_of_them(other.split()[-1])) and found != name]
    if not name or (sense := nearest_among(name, others)) is None:
        raise CannotTellError(thing, doubtful=True)
    names = [[one for one_name in kind if (one := one_of_them(one_name))] for kind in kinds]
    return next((at for at, kind in enumerate(names) if any(is_a(sense, one) for one in kind)), NEITHER)


def _by_the_word_before(before: str, name: str, kinds: Sequence[Sequence[str]]) -> int | None:
    """Where in ``kinds`` a thing belongs whose own name leaves it open, when the word before it is of that kind: a keyboard may be an
    instrument or not, a synthesizer is one, and so is a synthesizer keyboard."""
    first = things_called(one_of_them(before) or before)[:1]
    close = [at for at, kind in enumerate(kinds) if any(straight_above(name, things_called(name)[:1]) & straight_above(one, things_called(one)) for one in kind)]
    return next((at for at in close if any(is_a(sense, one) for sense in first for one in kinds[at])), None)


def _with_a_sense_in(name: str, kinds: Sequence[Sequence[str]]) -> bool:
    return any(is_a(sense, one) for sense in things_called(name) for kind in kinds for one in kind)


def _could_yet_be_one(name: str, kinds: Sequence[Sequence[str]]) -> bool:
    """Whether a thing none of whose senses is of a kind may be of one all the same, WordNet lacking the sense that was meant."""
    # A keyboard is put straight under "device", as a musical instrument is, which says too little to call the one not the other. Only
    # things are asked about: there is a Snake River and a Mobile River, and no snake is a mobile for that.
    if any(straight_above(name, things_called(name)[:1]) & straight_above(one, things_called(one)) for kind in kinds for one in kind):
        return True
    # WordNet puts a plantain with the vegetables and writes that it is a fruit.
    if any(is_a(sense, "produce") and said_to_be(sense, one) for sense in things_called(name) for kind in kinds for one in kind):
        return True
    # What a plant bears goes by the plant's name: a plantain, a chardonnay grape, a garlic. WordNet has said what an apple tree bears.
    if names_a_kind_of(name, "plant") and not names_a_kind_of(name, "produce") and any(
            names_a_kind_of(one, borne) for kind in kinds for one in kind for borne in ("plant_part", "produce")):
        return True
    # Its own last word is of a kind though the whole is not.
    last = one_of_them(name.split()[-1])
    return last is not None and last != name and _with_a_sense_in(last, kinds) and not _is_for_one(name)


def _is_for_one(name: str) -> bool:
    """Whether a name WordNet has whole is put somewhere its last word is not: a teddy bear is a plaything."""
    return first_sense_is_a("_".join(name.split()), "artifact") is True


def _same(word: str, kind: str) -> bool:
    """Whether a thing is called by the kind's own name: the "cars" of "ford edge cars"."""
    return len(kind.split()) == 1 and (word == kind.lower() or (one := one_of_them(word)) is not None and one == one_of_them(kind))


def _built_of(word: str, kinds: Sequence[Sequence[str]]) -> int:
    """A word WordNet does not have, written as two that it has, where the last is of a kind: "dragonfruit"."""
    if len(parts := two_run_together(word)) == 2 and (at := next((at for at, kind in enumerate(kinds) if any(
            is_a(sense, one) for sense in things_called(parts[1])[:1] for one in kind)), None)) is not None:
        return at
    raise CannotTellError(word, unknown=True)


@functools.lru_cache(maxsize=4096)
def two_run_together(word: str) -> tuple[str, ...]:
    """The two words a word WordNet does not have was written as, the longest last one there is: "dragon", "fruit". () where it was not."""
    for at in range(3, len(word) - 2) if one_of_them(word) is None else ():
        if things_called(word[:at]) and (last := one_of_them(word[at:])) and things_called(last):
            return word[:at], last
    return ()
