"""Who a question asks about, from the pages read for it: "who painted Guernica" comes to "Pablo Picasso".

What a look-up quotes is for somebody to read, and no later step can be asked about it. "Look up who painted Guernica and tell
me when he died" needs the name before its second question can be put at all.

Each person a sentence names is put where the question asks, "Pablo Picasso painted Guernica". The name can pass to another
operation when distinct pages directly state that clause. Reported speech, speculation, and competing names leave it open.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import urldefrag

from core.search.what_pages_agree_on import borne_out

__all__ = ["put_as_said", "who_it_was", "who_the_pages_say"]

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


def _states(sentence: str, claim: str) -> bool:
    """Check for the intact claim at the root of one affirmative declarative sentence."""
    from core.language.english_grammar import parse

    match = re.search(rf"(?<!\w){re.escape(claim.rstrip('.'))}(?!\w)", sentence, re.IGNORECASE)
    if match is None:
        return False
    read = parse(sentence)
    if read is None or any(token.is_quote or token.text in {"?", ";", "…"} for token in read):
        return False
    clause = read.char_span(*match.span())
    sentences = tuple(read.sents)
    if clause is None or len(sentences) != 1:
        return False
    root = sentences[0].root
    if root not in clause or root.pos_ not in {"VERB", "AUX"}:
        return False
    if any(token.dep_ == "neg" or token.tag_ == "MD" for token in read):
        return False
    # Outside the claim allow only punctuation and prepositional or temporal adjuncts to the same predicate.
    return all(token in clause or token.is_punct or token.dep_ in {"prep", "npadvmod"}
               for token in root.children)


def who_it_was(asked: str, said: Sequence[tuple[str, str]], words_of: Callable[[str], Iterable[str]]) -> str | None:
    """The one person the sentences in ``said``, each (the page it is from, what it says), agree that ``asked`` asks about.
    None where they agree on nobody, or it cannot be read now. Not on her event loop."""
    form = put_as_said(asked)
    if form is None:
        return None
    names: dict[str, str] = {}
    pages: dict[str, set[str]] = {}
    for place in borne_out(asked, said, words_of)[:_SENTENCES]:
        page, sentence = said[place]
        if not page:
            continue
        for name in _people_in(sentence):
            key = name.casefold()
            if key not in asked.casefold() and _states(sentence, form.format(name)):
                names.setdefault(key, name)
                pages.setdefault(key, set()).add(page)
    if len(pages) != 1:
        return None
    key, = pages
    return names[key] if len(pages[key]) >= _PAGES else None


def _page(row: Mapping[str, Any]) -> str:
    if row.get("fetched") is True and row.get("resolved_url"):
        return urldefrag(str(row.get("canonical_url") or row["resolved_url"]))[0]
    if row.get("source") and type(row.get("doc_id")) is int:
        return f"corpus:{row['source']}:{row['doc_id']}"
    return ""


def who_the_pages_say(asked: str, result: Any) -> str:
    """The person ``asked`` asks after, from the result of a search for it. Raises ``ValueError`` where its pages do not agree on
    one."""
    from core.search.research_pipeline import _tokenize, sentences_read_in

    if not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
        raise ValueError("the step did not give a result that did what it was asked")
    readings = ((page, str(row.get("text") or row.get("snippet") or ""))
                for row in result.get("chunks") or result.get("results") or ()
                if isinstance(row, Mapping) and (page := _page(row)))
    said = sentences_read_in(readings, longest=240, shortest=_A_SENTENCE)
    name = who_it_was(asked, [(page, sentence) for sentence, page in said.items()], _tokenize)
    if name is None:
        raise ValueError(f"the pages read do not agree on {asked}")
    return name
