"""What a text calls things: the names it says it gives them, and a question of hers asked in those names.

A page names its things its own way, and sometimes says so: "a board of eight rows (called ranks) and eight columns
(called files)", "horizontal rows are called ranks". Her questions are in plain words, and her reader of what follows
knows English and none of a page's names. Her board reader asked "a rook moves any number of squares along a row or a
column" of Chess's "a rook can move any number of squares along a rank or file", and it followed at 0.027. Her binder
(core/language/asked_in_its_words.py) renames only what every one of her questions shares, and "row" is in three of
eleven, so it never asked it as "rank".

A name is read from a sentence's parse. It is a noun her parser makes the predicate of a verb's object ("oprd"), where
the verb gives a name: her dictionary has a sense of it that is a kind of naming (core/language/what_a_word_names.py).
What is named is the verb's passive subject ("rows are called ranks"), its object ("players call the rows ranks"), or
the noun its clause is said of ("rows, called ranks").

A name read here names a kind as the named word does, so both are plural, or both singular with an indefinite
article ("a row is called a rank"). "A piece called the king" names one piece and says nothing of what pieces are
called, and "a special move called castling" names one move. A name of more than one word ("back rank") is kept whole.
A word given two names is read as given neither, since one name is taken for one thing.

Not read: a name given with "as" ("referred to as White"), which her parser makes a preposition's object, and a
sentence of what a thing is ("the horizontal rows are ranks"), which says what a thing is as often as what it is
called. Her parser also reads "six pits, termed houses" with "termed" an adjective on "houses", and that name is
missed.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any

__all__ = ["in_the_names_given", "names_given"]

#: The relation her parser gives a noun said of what a verb's object or passive subject is made, or called.
_PREDICATE = "oprd"
#: The relations her parser gives what a verb of naming names: its passive subject, its object.
_NAMED = frozenset({"nsubjpass", "dobj"})
#: The relation her parser gives a verb's clause said of a noun ("rows, called ranks").
_SAID_OF = "acl"
#: What says a noun of only some of its kind: a noun or an adjective before it ("console applications", "crowned
#: pieces"), a phrase or a clause after it that says which ("a piece with such a move", "a variation that involves a
#: sacrifice", "a sequence leading to checkmate"). Her grammar cannot tell an adjective every one of the kind has
#: ("horizontal rows") from one that picks some out, and both are read as narrowing.
_NARROWING = frozenset({"compound", "amod", "prep", "relcl", "acl"})


def names_given(texts: Iterable[str]) -> dict[str, str]:
    """{the lemma of what is named: the name the texts give it}, read from each line of each text; empty where there
    is no parser or no name is given."""
    from core.language.english_grammar import parse

    found: dict[str, set[str]] = {}
    for text in texts:
        for line in str(text or "").splitlines():
            line = " ".join(line.split())
            if not line:
                continue
            doc = parse(line)
            for token in doc if doc is not None else ():
                named = _named_by(token)
                if named is not None:
                    found.setdefault(named[0], set()).add(named[1])
    return {word: next(iter(names)) for word, names in found.items() if len(names) == 1}


def _named_by(name: Any) -> tuple[str, str] | None:
    """(what is named, its name), where ``name`` is a noun a verb of naming gives a kind; else None."""
    from core.language.what_a_word_names import gives_a_name

    if name.dep_ != _PREDICATE or name.pos_ != "NOUN":
        return None
    verb = name.head
    if verb.pos_ != "VERB" or not gives_a_name(verb.lemma_.lower()):
        return None
    named = verb.head if verb.dep_ == _SAID_OF else next((c for c in verb.children if c.dep_ in _NAMED and c.i != name.i), None)
    if named is None or named.pos_ != "NOUN" or _narrowed(named, verb) or not _a_kind_as_the_other(named, name):
        return None
    words = [*(c.text.lower() for c in name.children if c.dep_ == "compound" and c.i < name.i), name.lemma_.lower()]
    word, said = named.lemma_.lower(), " ".join(words)
    return (word, said) if said != word else None


def _narrowed(named: Any, verb: Any) -> bool:
    """Whether ``named`` is said of only some of its kind, by something other than the verb that names it. A name given
    those is no name of the kind: Wikipedia's Chess says "a forced variation that involves a sacrifice and usually
    results in a tangible gain is called a combination", and no other variation is."""
    return any(c.dep_ in _NARROWING and c.i != verb.i for c in named.children)


def _a_kind_as_the_other(named: Any, name: Any) -> bool:
    number = named.morph.get("Number")
    if not number or number != name.morph.get("Number"):
        return False
    if number == ["Plur"]:
        return not any(_definite(c) for c in name.children)
    return any(_indefinite(c) for c in named.children) and any(_indefinite(c) for c in name.children)


def _definite(token: Any) -> bool:
    return token.dep_ == "det" and token.morph.get("Definite") == ["Def"]


def _indefinite(token: Any) -> bool:
    return token.dep_ == "det" and token.morph.get("Definite") == ["Ind"]


def in_the_names_given(question: str, names: Mapping[str, str], kept: Collection[str] = ()) -> str:
    """``question`` with each word the text names otherwise said by that name, in the word's own number, and an
    indefinite article before it as the name takes one. ``kept`` are the words the question took from the text, and
    are never renamed. The question as it is where it has none of ``names``, or there is no parser."""
    if not names or not str(question or "").strip():
        return question
    from core.language.english_grammar import indefinite_article, parse, plural

    doc = parse(str(question))
    if doc is None:
        return question
    keep = {w.lower() for k in kept for w in str(k).split()}
    words = [t.text_with_ws for t in doc]
    changed = False
    for token in doc:
        said = token.text.lower()
        word = token.lemma_.lower()
        if said in keep or word not in names or not (token.pos_ == "NOUN" or said in (word, plural(word))):
            continue
        name = names[word]
        many = token.tag_ == "NNS" or (said != word and said == plural(word))
        new = plural(name) if many else name
        words[token.i] = (new[:1].upper() + new[1:] if token.text[:1].isupper() else new) + token.whitespace_
        before = doc[token.i - 1] if token.i else None
        if not many and before is not None and _indefinite(before) and before.head.i == token.i:
            article = indefinite_article(name)
            words[before.i] = (article.capitalize() if before.text[:1].isupper() else article) + before.whitespace_
        changed = True
    return "".join(words) if changed else question
