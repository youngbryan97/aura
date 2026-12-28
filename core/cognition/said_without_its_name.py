"""Whether words point at a thing without giving its name: "it", or "the app I need for work".

Both are read from the grammar of the words alone, whatever is asked for with them.
"""
from __future__ import annotations

from core.language.english_grammar import parse

__all__ = ["only_described", "stands_for_what_was_named_before"]


def only_described(said: str, at: tuple[int, int]) -> bool:
    """Whether the words say which thing is meant without its name, as "the app I need for work" does and "Blender" does not."""
    document = parse(said)
    inside = [word for word in document or () if not word.is_punct and word.idx < at[1] and word.idx + len(word) > at[0]]
    heads = [word for word in inside if word.head.i == word.i or word.head not in inside]
    return (bool(heads) and all(word.pos_ in ("NOUN", "PRON") for word in heads)
            and not any(word.pos_ == "PROPN" for word in inside)
            and any(word.pos_ == "PRON" or any(child.dep_ in ("det", "poss") for child in word.children)
                    for word in heads))


def stands_for_what_was_named_before(words: str) -> bool:
    """Whether a word in ``words`` stands for something named before them, as "it" does in "make it a watercolor". In "draw an owl
    and give it a hat" it has the owl to stand for."""
    return any(word.pos_ == "PRON" and "3" in word.morph.get("Person") + (["3"] if "Dem" in word.morph.get("PronType") else [])
               and {"Prs", "Dem"} & set(word.morph.get("PronType")) and word.dep_ != "poss"
               and not any(one.pos_ in ("NOUN", "PROPN") for one in word.doc[:word.i]) for word in parse(words) or ())
