"""Read quoted values and complete adjacent noun phrases from an owner's words."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Any

from core.cognition.units_asked_about import nominal_role
from core.cognition.what_each_input_is import _back, _in_plain_words, _read_as_asked, _written_in, _role_words, Held
from core.language.action_authority import action_source
from core.language.english_grammar import parse
from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates

# These delimit coordinated or prepositional operands. The nouns are supplied
# by the current form, and the quoted material is never parsed as a directive.
_SEPARATOR = re.compile(r"\s*(?:[,;]|\b(?:and|with|using|for)\b)\s*", re.I)
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.I)
_DESIGNATION = re.compile(r"^\s+as\s+", re.I)


def noun_phrase_role(phrase: str) -> str:
    phrase = _ARTICLE.sub("", phrase.strip().rstrip(".").strip())
    if not phrase or len(phrase) > 160:
        return ""
    # A field description can contain a noun that the interrogative
    # grammar mistags as a verb. Recheck its whole phrase as a subject.
    if role := nominal_role(f"Which {phrase}?"):
        return role
    document = parse(f"The {phrase} is specified.")
    if not document:
        return ""
    subject = [word for word in document if word.dep_ == "nsubjpass" and word.head.lemma_ == "specify"
               and word.pos_ == "NOUN"]
    if len(subject) != 1:
        return ""
    words = _role_words(subject[0])
    if (set(words) != set(document[1:-3]) or any(word.dep_ not in {"amod", "compound"} for word in words[:-1])):
        return ""
    return " ".join(word.lemma_.casefold() for word in words)


def directed_document(said: str) -> tuple[Any, Any, int] | None:
    """One directed act, with the quoted material replaced by literal placeholders."""
    if not action_source(said).allows(0, len(said)):
        return None
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if directed_predicates(document) != {root.i} or denied_predicates(document):
        return None
    return document, root, _back(written, root.idx + len(root.text) - ahead)


def adjacent_roles(said: str, exact: Sequence[Held], roles: Collection[str]) -> dict[tuple[int, int], set[str]]:
    """Recover a complete role on either side of each quote, without following parser attachment errors."""
    directed = directed_document(said)
    if directed is None:
        return {}
    _, _, action_end = directed
    quoted = [one for one in exact if one.sort == "quoted words" and one.at is not None]
    result: dict[tuple[int, int], set[str]] = {}
    for index, one in enumerate(quoted):
        left, right = one.at
        earlier = quoted[index - 1].at[1] if index else action_end
        later = quoted[index + 1].at[0] if index + 1 < len(quoted) else len(said)
        before = _SEPARATOR.split(said[earlier:left])[-1].strip().rstrip(":=").strip()
        after = said[right:later]
        named = [noun_phrase_role(before)]
        if match := _DESIGNATION.match(after):
            named.append(noun_phrase_role(_SEPARATOR.split(after[match.end():])[0]))
        observed = set(named) & set(roles)
        if observed:
            result[one.at] = observed
    return result
