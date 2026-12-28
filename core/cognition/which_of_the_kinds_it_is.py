"""Which of the kinds that are asked about a thing is one of, by the sort of thing it is and by what is written of it."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from core.language.which_kind_it_is import NEITHER, CannotTellError, the_one_beside, the_one_it_is

if TYPE_CHECKING:
    from core.knowledge.what_sort_of_thing import Sort


def _by_its_company(thing: str, kinds: tuple[tuple[str, ...], ...], held: Sequence[Mapping[str, Any]]) -> tuple[int, str] | None:
    """Where a thing belongs whose word means two, by what else is had, and what that makes it."""
    try:
        at = the_one_beside(thing, kinds, tuple(dict.fromkeys(one["what"] for one in held if one["what"] != thing)))
    except CannotTellError:
        return None
    return at, one_of(kinds[at][0]) if at != NEITHER else "thing of another kind"


def one_of(things: str) -> str:
    """The word for one of ``things``: "kiwi" for "kiwis"."""
    from core.language.what_a_word_names import one_of_them

    return one_of_them(things) or (things[:-1] if things.endswith("s") and not things.endswith("ss") else things)


def _as_told(thing: str, meanings: Mapping[str, str], kinds: tuple[tuple[str, ...], ...]) -> tuple[int, str] | None:
    """Where the thing belongs by what ``meanings`` says it is, and the word that put it there."""
    from core.knowledge.what_sort_of_thing import Sort
    from core.language.what_a_word_names import things_called

    words = re.findall(r"[a-z]+", meanings.get(one_of(thing), "").lower())
    words = words[1:] if words[:1] in (["a"], ["an"], ["the"]) else words
    if not words or not (head := _head_of(" ".join(words))) or not things_called(head):
        return None
    at = _placed_by(head, Sort(" ".join(words), True, frozenset(words)), kinds)
    return None if at is None else (at, " ".join(words))


def _placed(thing: str, kinds: tuple[tuple[str, ...], ...], by_article: dict[str, int]) -> int:
    """Where in ``kinds`` the thing belongs, by WordNet, and by her encyclopedia where WordNet has not the word. What an article told is
    kept in ``by_article``, so that whoever goes over the count need not open the library again."""
    from core.language.what_a_word_names import names_a_kind_of, one_of_them

    if "," in thing:
        # "5 violins, cellos": however they are shared out, all five are of the one kind both are of.
        if len(at := {_placed(one.strip(), kinds, by_article) for one in thing.split(",")}) == 1:
            return at.pop()
        raise CannotTellError(thing)
    holds, _, held = thing.partition(" of ")
    if held and holds not in ("pair", "pairs", "set", "sets"):
        # "A loaf of bread" is a loaf, and it is bread.
        placed = {at for at in (_placed(holds, kinds, by_article), _placed(held, kinds, by_article)) if at != NEITHER}
        # Tea is a bush first, and a cup of tea is a drink: any meaning of what is held counts, for it is there by the cup.
        placed = placed or {at for at, kind in enumerate(kinds) if any(names_a_kind_of(held, one_of_them(name) or name) for name in kind)}
        if len(placed) != 1:
            raise CannotTellError(thing)  # her dictionary does not call water a drink, and it may still be meant
        return placed.pop()
    try:
        return the_one_it_is(thing, kinds)
    except CannotTellError as why:
        if not (why.unknown or why.doubtful):
            raise
        if thing not in by_article:
            by_article[thing] = _by_its_article(thing, kinds, doubtful=why.doubtful)
        return by_article[thing]


def _by_its_article(thing: str, kinds: tuple[tuple[str, ...], ...], *, doubtful: bool) -> int:
    """The kind an article of that name puts it in. The article of just that name is heard first, and only it, or one that gives its
    own subject the name, may say none of them: what else goes by the name says nothing of what was meant. Where the word is known to mean two things, no other article is heard."""
    from core.knowledge.what_sort_of_thing import sorts_of, titled_as
    from core.language.what_a_word_names import first_sense_is_a, things_called
    from core.language.which_kind_it_is import two_run_together

    *before, last = thing.split()
    endings = dict.fromkeys(last[:len(last) - cut] for cut, ending in ((1, "s"), (2, "es"), (0, "")) if last.endswith(ending))
    if len(last) > 5 and last.endswith("es") and last[-3] == last[-4]:
        endings[last[:-3]] = None
    apart = two_run_together(last)
    names = tuple(" ".join((*before, one)) for one in (*endings, *((" ".join(apart),) if apart else ())))
    # "Autumn royal grapes" has its article under "Autumn Royal", which says it is a grape.
    called = (" ".join(before),) if before else ()
    # An article headed "Ambrosia (apple)" says that an ambrosia apple is an apple.
    if before and not doubtful and any(titled_as(called[0]) & {one} for one in endings):
        return the_one_it_is(last, kinds)
    if doubtful and before:
        # What a drum is says what an electric drum is.
        names += tuple(endings)
    own, others, given = [], [], []
    try:
        read = sorts_of((*names, *called))
    except TimeoutError as why:
        # On a busy machine a count came out without a thing whose article had not been reached (27 December 2026).
        raise CannotTellError(thing, doubtful=doubtful) from why
    for name, sorts in zip((*names, *called), read, strict=True):
        for sort in sorts:
            if name in called and sort.said.split()[-1] not in endings:
                continue
            # Nobody has eleven of a liquid, a town or a singer, so an article that says so is not about these.
            if (head := _head_of(sort.said)) and things_called(head) and not first_sense_is_a(head, "person"):
                # "Violins" is the title of something else than a violin. A garlic has no other name to have its article under.
                if sort.own and (name != thing or len(endings) == 1) or doubtful and before and sort.given and name not in endings:
                    own.append(_placed_by(head, sort, kinds))
                elif not sort.a_group:
                    (given if sort.given else others).append(_placed_by(head, sort, kinds))
    for heard in (own,) if doubtful else (own, [*others, *given]):
        if len(found := {at for at in heard if at not in (None, NEITHER)}) == 1:
            return found.pop()
        if found:
            break
        # An oil painting called "Garlic" is no vegetable, and says nothing of the garlic whose own article left it open.
        if (sure := own if heard is own else given if not own else []) and None not in [*sure, *heard]:
            return NEITHER
    # Two words run together that are the name of nothing else are what the last one is.
    if apart and not before and not own and not others and not given:
        return the_one_it_is(apart[1], kinds)
    raise CannotTellError(thing, doubtful=doubtful)


def _head_of(said: str) -> str:
    """The thing an article says its subject is, by the longest name WordNet has for it: "bass drum", "drum"."""
    from core.language.what_a_word_names import one_of_them, whole_names_ending_in

    parts = said.split()
    head = next((one for at in range(len(parts)) if (one := one_of_them(" ".join(parts[at:])))), "")
    if head and len(head.split()) == 1 and len(parts) > 1 and len(parts[-2]) > 3:
        # "A string instrument" is written "stringed instrument" in WordNet, and that is a musical one.
        head = next((one for one in whole_names_ending_in(head) if len(one.split()) == 2 and one.startswith(parts[-2][:-1])), head)
    return head


def _placed_by(head: str, sort: Sort, kinds: tuple[tuple[str, ...], ...]) -> int | None:
    """Where ``head``, what an article says a thing is, stands among ``kinds``; None where that is not told."""
    from core.language.what_a_word_names import names_a_kind_of, one_of_them

    # "A plucked instrument" is a musical one where the article speaks of music.
    fits = [at for at, kind in enumerate(kinds) for name in kind if len(named := name.split()) == 2 and one_of_them(named[1]) == head
            and any(named[0].startswith(word) and 2 * len(word) > len(named[0]) for word in sort.words)]
    if len(fits) == 1:
        return fits[0]
    if any(names_a_kind_of(one_of_them(name) or name, head) and (one_of_them(name) or name) != head for kind in kinds for name in kind):
        # An instrument may be a musical one: the wider word does not say that it is none.
        return None
    try:
        return the_one_it_is(head, kinds)
    except CannotTellError as why:
        # An article that says "drum" does not mean the fish.
        return NEITHER if why.doubtful else None
