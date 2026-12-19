"""Who a question asks about, from the pages read for it: "who painted Guernica" comes to "Pablo Picasso".

What a look-up quotes is for somebody to read, and no later step can be asked about it. "Look up who painted Guernica and tell
me when he died" needs the name before its second question can be put at all.

Each person a sentence names is put where the question asks, "Pablo Picasso painted Guernica", and her reader of entailment
says how likely that is to follow from the sentence. A page has one vote, however often it says so. A name is given only where
two pages bear it out and no other name has as many, so that a bridge with two designers comes to neither of them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from core.search.what_pages_agree_on import borne_out

__all__ = ["put_as_said", "who_it_was", "who_the_pages_say"]

#: How likely a sentence has to make it. Her reader is near 0 or near 1 for nearly all of them.
_FOLLOWS = 0.9
#: How many pages have to say so.
_PAGES = 2
#: Shorter than this, what stands between two full stops is no sentence.
_A_SENTENCE = 20
#: How many sentences are read for it, the nearest to the question first.
_SENTENCES = 40


def put_as_said(asked: str) -> str | None:
    """A question that asks who, said as a statement with {} where the name goes. None where it asks something else."""
    from core.language.english_grammar import parse

    read = parse(str(asked or "").strip().rstrip("?").strip())
    who = [word for word in read if word.tag_ == "WP" and word.lemma_.casefold() in ("who", "whom")] if read is not None else []
    if len(who) != 1 or "{" in read.text or "}" in read.text:
        return None
    who, = who
    does = next((above for above in who.ancestors if above.pos_ in ("VERB", "AUX")), None)
    if does is None:
        return None
    subject = next((word for word in does.children if word.dep_ in ("nsubj", "nsubjpass") and word != who), None)
    if subject is None and who.i == 0:
        # All of it but who, whatever her grammar makes of a title in it: "who wrote Gone with the Wind".
        return f"{{}} {_as_written(read[1:])}."
    rest = [word for word in sorted(does.subtree, key=lambda word: word.i)
            if word != who and not (word.is_punct and word.i == does.right_edge.i)]
    if subject is None:
        return f"{{}} {_as_written(rest)}."
    # "Who was the architect of it" asks it the other way round: "the architect of it was {}". "Did" is said by the verb.
    theirs = list(subject.subtree)
    after = [word for word in rest if word not in theirs and not (word.lemma_ == "do" and word.dep_ == "aux")]
    return f"{_as_written(theirs)} {_as_written(after)} {{}}."


def _as_written(words: Iterable[Any]) -> str:
    return "".join(word.text_with_ws for word in words).strip()


def _people_in(sentence: str) -> list[str]:
    from core.language.english_grammar import whole

    read_names = whole()
    if read_names is None:
        return []
    return list(dict.fromkeys(name for one in read_names(sentence).ents if one.label_ == "PERSON"
                              if (name := one.text.removesuffix("'s").removesuffix("’s").strip(" ,.;:()[]\"'"))))


def _the_same(one: str, other: str) -> bool:
    """Whether two names can be one person's: all the words of the shorter are in the longer, and the two end alike."""
    short, long = sorted((one.casefold().split(), other.casefold().split()), key=len)
    return set(short) <= set(long) and short[-1] == long[-1]


def who_it_was(asked: str, said: Sequence[tuple[str, str]], words_of: Callable[[str], Iterable[str]]) -> str | None:
    """The one person the sentences in ``said``, each (the page it is from, what it says), agree that ``asked`` asks about.
    None where they agree on nobody, or it cannot be read now. Not on her event loop."""
    from core.epistemics.what_her_record_refutes import how_likely_each_follows

    form = put_as_said(asked)
    if form is None:
        return None
    votes: dict[str, dict[str, float]] = {}
    for place in borne_out(asked, said, words_of)[:_SENTENCES]:
        page, sentence = said[place]
        named = [name for name in _people_in(sentence) if name.casefold() not in asked.casefold()]
        for name, how in zip(named, how_likely_each_follows(sentence, [form.format(name) for name in named]) or (), strict=False):
            if how >= _FOLLOWS:
                by = votes.setdefault(name, {})
                by[page] = max(by.get(page, 0.0), how)
    people: list[list[str]] = []
    for name in sorted(votes, key=lambda name: (-len(name.split()), name)):
        same = [person for person in people if _the_same(name, person[0])]
        # A surname two people here share is neither's.
        if len(same) == 1:
            same[0].append(name)
        elif not same:
            people.append([name])
    pages = [len({page for name in person for page in votes[name]}) for person in people]
    if not pages or max(pages) < _PAGES or pages.count(max(pages)) > 1:
        return None
    names = people[pages.index(max(pages))]
    # The fullest form that as many pages use as a name needs. One page's "Christopher Tolkien" is not who another calls Tolkien.
    sure = [name for name in names if len(votes[name]) >= _PAGES]
    return max(sure, key=lambda name: (len(name.split()), len(votes[name]), len(name)), default=min(names, key=len))


def who_the_pages_say(asked: str, result: Any) -> str:
    """The person ``asked`` asks after, from the result of a search for it. Raises ``ValueError`` where its pages do not agree on
    one."""
    from core.search.research_pipeline import _tokenize, sentences_read_in

    if not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
        raise ValueError("the step did not give a result that did what it was asked")
    # Every article of her library has the same source, and an id of its own.
    said = sentences_read_in(((str(row.get("url") or row.get("doc_id") or row.get("title") or ""),
                               str(row.get("text") or row.get("snippet") or ""))
                              for row in result.get("chunks") or result.get("results") or ()), longest=240, shortest=_A_SENTENCE)
    name = who_it_was(asked, [(page, sentence) for sentence, page in said.items()], _tokenize)
    if name is None:
        raise ValueError(f"the pages read do not agree on {asked}")
    return name
