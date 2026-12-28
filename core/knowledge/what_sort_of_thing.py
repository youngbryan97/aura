"""What sorts of thing go by a name, as her own encyclopedia opens its articles: a balafon is a "gourd-resonated xylophone".

An article begins by saying what its subject is, so the noun after "is" in its first sentence is the sort. Where that noun only
gathers or sorts ("a family of musical instruments", "a grape variety"), the sort is what it gathers. Every article under the name is
read, for each may be another sense of it: "Pipa" is a lute, and "Pipa (frog)" is not. Nothing leaves this machine, and no model reads.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any

__all__ = ["Sort", "sort_told", "sorts_of", "titled_as"]

#: As much of an article as its first sentence is looked for in.
_OPENING = 700
#: As much of a list of the things that go by one name as is read.
_A_LIST = 6000
#: How many articles that hold a name are looked at for one that gives it to its subject, and the longest that may take.
_READ, _WITHIN_S = 150, 1.0


#: What ends the run of words that says what a thing is: "a lute | used in", "an instrument | that".
_ENDS_IT = frozenset({"ADP", "PRON", "AUX", "SCONJ", "PART"})


@dataclass(frozen=True, slots=True)
class Sort:
    """What one article says its subject is. ``own`` where the article is of just that name, ``words`` are those it opens with,
    ``a_group`` says the name is that of a genus or family (Kora is a genus of snails, and no snail is a kora), and ``given`` that the
    article is of another title and gives its subject this name too: the mbira, or kalimba."""

    said: str
    own: bool
    words: frozenset[str]
    a_group: bool = False
    given: bool = False


def _sort_said(opening: str, title: str) -> tuple[str, bool]:
    """What the first sentence says its subject is, in its own words: "ancient side blown bamboo flute". "" where it says none.
    Beside it, whether that is of the members of a group the name is given to."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import (
        first_sense_is_a,
        names_a_kind_of,
        things_called,
    )

    # Pronunciations and other names stand in brackets, and some lost their words when the article was kept: "The erhu (; ) is".
    plain = " ".join(re.sub(r"\s*\([^()]*\)", "", re.sub(r"\([^()]*\)", "", opening.rsplit("]]", 1)[-1])).split())
    # The name itself is lost where it stood in another script: "The  is a Japanese lute".
    plain = re.sub(r"^(The|An?)?\s*\b(is|are) ", lambda hit: f"{hit[1] or 'The'} {re.sub(r' [(].*', '', title)} {hit[2]} ", plain)
    if (said := parse(re.sub(r"(?<=\w)-(?=\w)", " ", plain))) is None:
        return "", False
    first = next(iter(said.sents), None)
    is_at = next((one.i for one in first if one.lemma_ == "be" and one.i > first.start and "Pres" in one.morph.get("Tense")), None) if first else None
    if is_at is None or any(one.dep_ == "neg" for one in first if one.i < is_at + 3):
        return "", False
    words: list[Any] = []
    a_group = False
    for one in said[is_at + 1:first.end]:
        # "A family of woodwinds and a member of another" says two things of it, and the first is enough.
        another = one.pos_ == "CCONJ" and bool(words) and words[-1].pos_ in ("NOUN", "PROPN") and one.i + 1 < first.end and said[one.i + 1].pos_ == "DET"
        if one.pos_ not in _ENDS_IT and one.text not in ".;:" and not another:
            words += [one] if one.pos_ in ("NOUN", "PROPN", "ADJ", "VERB") else []
            continue
        kept, gathered = _up_to_the_thing(words)
        if kept and one.lower_ == "of" and not things_called(kept[-1].lemma_.lower()) and (of_them := _gathered_after(one, first.end)):
            # "The lowest member of the guitar family" is one of the guitars.
            return " ".join(word.lower_ for word in of_them), False
        if kept or not gathered or one.lower_ not in ("of", "for"):
            # A family of instruments is not one: the name is each one's.
            return (" ".join(word.lower_ for word in kept) or _by_her_other_reader(plain, title),
                    # Somebody can be another's instrument, and an instrument is no living thing for that.
                    a_group and bool(kept) and first_sense_is_a(kept[-1].lemma_.lower(), "organism") is True)
        a_group |= any(names_a_kind_of(word.lower_, "taxonomic_group") for word in gathered) and not any(word.lower_ == "species" for word in gathered)
        words = []
    return " ".join(word.lower_ for word in _up_to_the_thing(words)[0]), a_group


def _gathered_after(of: Any, end: int) -> list[Any]:
    """What a group named after "of" gathers, in its words: "guitar" for "of the guitar family". Empty where no group is named there."""
    words = []
    for one in of.doc[of.i + 1:end]:
        if one.pos_ in _ENDS_IT or one.text in ".;:,":
            break
        words += [one] if one.pos_ in ("NOUN", "PROPN", "ADJ") else []
    return _up_to_the_thing(words)[0] if words and _gathers(words[-1]) else []


def _listed_senses(name: str, page: str) -> list[Sort]:
    """What a list of the things that go by a name says each is: "* Rubab (instrument) or rabab, a plucked instrument"."""
    found, under = [], ""
    for line in page.splitlines():
        if not (item := re.match(r"\*\s*(.+)", line)):
            # The heading a sense stands under says what it is a sense in: "Music."
            under = line if line.strip() else under
            continue
        named, comma, what = item[1].partition(", ")
        if not comma or name not in re.findall(r"[a-z]+", named.lower()) or not re.match(r"an? ", what):
            continue
        if (said := _sort_said(f"It is {what}", name))[0]:
            found.append(Sort(said[0], False, frozenset(re.findall(r"[a-z]+", f"{under} {what}".lower())), said[1], True))
    return found


def sort_told(sentence: str, name: str) -> str:
    """What a sentence about ``name`` says it is, by the reader of an article's opening. "" where it says no such thing."""
    return _sort_said(sentence, name)[0]


def _up_to_the_thing(words: list[Any]) -> tuple[list[Any], list[Any]]:
    """``words`` up to the last that names a thing, and those passed on the way that only gather things: "a green-skinned
    grape variety" sorts grapes, and "a bamboo flute traditionally used" is a flute."""
    from core.language.what_a_word_names import one_of_them

    kept, gathered = list(words), []
    while kept:
        last = kept[-1]
        if last.pos_ in ("NOUN", "PROPN") and _gathers(last):
            gathered.append(last)
        elif last.pos_ == "NOUN" and not last.lower_.endswith("ing") or last.pos_ in ("NOUN", "PROPN") and one_of_them(last.lower_) is not None:
            break
        kept.pop()
    return kept, gathered


def _gathers(noun: Any) -> bool:
    """Whether the word sorts or gathers things and is none itself: "family", "variety", "species", "name"."""
    from core.language.what_a_word_names import first_sense_is_a

    # A substance is matter to WordNet and also a part, which is a relation: the first sense of "lute" is a paste.
    return any(first_sense_is_a(form, "abstraction") and not first_sense_is_a(form, "physical_entity") for form in {noun.lower_, noun.lemma_.lower()})


def _by_her_other_reader(plain: str, title: str) -> str:
    """What the reader of definitions takes the subject to be, by one word: "liquid"."""
    from core.epistemics.what_a_thing_is import definitions_in, thing_named
    from core.language.what_a_word_names import first_sense_is_a

    named = thing_named(title)
    return next((said for said, _ in definitions_in(plain, *named) if not first_sense_is_a(said, "abstraction")), "") if named else ""


@functools.lru_cache(maxsize=2048)
def sorts_of(names: tuple[str, ...]) -> tuple[tuple[Sort, ...], ...]:
    """For each of ``names``, what each article of that name in her encyclopedia says its subject is. Empty where it has none, or is
    not on this machine. TimeoutError where the search did not finish: what was not found then may be there."""
    from core.knowledge.local_corpus import get_local_corpus_store

    store = get_local_corpus_store()
    families = store.titled_many(names, passage_chars=_OPENING)
    lists = [name for name in names if any("refer to" in hit.snippet[:120] for hit in families.get(name, ()))]
    pages = store.titled_many(tuple(lists), passage_chars=_A_LIST) if lists else {}
    listed = {name: [one for hit in pages.get(name, ()) if "refer to" in hit.snippet[:120] for one in _listed_senses(name, hit.snippet)] for name in lists}
    return tuple((*(
        Sort(said[0], hit.title in (name[:1].upper() + name[1:], name.title()), frozenset(re.findall(r"[a-z]+", hit.snippet.lower())), said[1], given)
        for given, hits in ((False, families.get(name, ())), (True, _also_called(name, store))) for hit in hits
        # A list of the senses says "may refer to", and its first "is" is about one of them.
        if "refer to" not in hit.snippet[:120] and "(disambiguation)" not in hit.title and (said := _sort_said(hit.snippet, hit.title))[0]
    ), *listed.get(name, ())) for name in names)


@functools.lru_cache(maxsize=4096)
def titled_as(name: str) -> frozenset[str]:
    """What the brackets after ``name`` say in the titles of her encyclopedia: "Fuchsia (color)" and "Fuchsia (moth)" say it can be a
    color and a moth. They tell its articles apart, so each is said of one of them, and none says which is meant."""
    from core.knowledge.local_corpus import get_local_corpus_store

    titles = (hit.title for hit in get_local_corpus_store().titled_many((name,), passage_chars=1).get(name, ()))
    return frozenset(said[1].casefold() for title in titles if (said := re.fullmatch(rf"{re.escape(name)}\s+\(([^()]+)\)", title, re.IGNORECASE)))


def _also_called(name: str, store: Any) -> list[Any]:
    """The articles that give ``name`` as another name of their subject, before they say what it is: "The shruti box (sruti box or
    surpeti) is an instrument"."""
    # Alone between its marks: in "the starfruit plume moth" it is part of another name.
    said = re.compile(rf"(?:^|[(,;/]|\b(?:or|as|called|the|an?|simply|and))\s*[\"'“‘]?{re.escape(name)}s?[\"'”’]?\s*(?:$|[),;/(]|\b(?:or|and)\b)", re.IGNORECASE)
    try:
        hits = store.search(name, limit=_READ, deadline_s=_WITHIN_S, as_written=True, opening_chars=_OPENING, require_complete=True)
    except LookupError:
        return []
    return [hit for hit in hits if not hit.title.casefold().startswith(name.casefold()) and said.search(re.split(r"\b(?:is|are|was|were)\b", hit.snippet, maxsplit=1)[0])]
