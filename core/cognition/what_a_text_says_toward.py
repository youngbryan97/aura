"""The statements of a text that bear on a goal, nearest in meaning first.

Her research fetched pages and asked her model for "the most important,
concrete facts" in them. Which sentences of a page bear on what she went
looking for is a reading her encoder makes, the same one the_part_that_answers
makes for a single answer. Which of them state anything is a reading of their
grammar: a clause with a subject and a finite verb says something of
something, and a menu item, a heading or a button label does not.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("Aura.Cognition.WhatATextSaysToward")

__all__ = ["states_something", "statements_toward"]

#: How much of a text is read, the same as a page read for an answer (asking_her_sources.A_PAGE_READ).
A_TEXT_READ = 60_000
#: Dependency relations that name a clause's subject, in Universal Dependencies.
_SUBJECTS = frozenset({"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"})


def _finite(token: Any) -> bool:
    return "Fin" in token.morph.get("VerbForm") or any(
        child.dep_ in {"aux", "auxpass"} and "Fin" in child.morph.get("VerbForm") for child in token.children
    )


def states_something(sentence: Any) -> bool:
    """Whether a parsed sentence is a clause that states: its head is a finite verb with a subject, and it is not put
    as a question."""
    root = sentence.root
    if str(sentence.text).rstrip().endswith("?"):
        return False
    return root.pos_ in {"VERB", "AUX"} and _finite(root) and any(c.dep_ in _SUBJECTS for c in root.children)


def statements_toward(goal: str, text: str, *, at_most: int) -> list[str] | None:
    """Up to ``at_most`` statements of ``text``, nearest ``goal`` in meaning first. None where the grammar of English
    or her encoder cannot be had now, so the caller can tell "nothing here bears on it" ([]) from "not read".
    Blocking: call it off the event loop."""
    import numpy as np

    from core.language.english_grammar import parse
    from core.language.learned_matcher import embed_sentences

    goal = " ".join(str(goal or "").split())
    if not goal or at_most < 1:
        return []
    statements: list[str] = []
    for line in str(text or "")[:A_TEXT_READ].splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        doc = parse(line)
        if doc is None:
            return None
        for sentence in doc.sents:
            words = " ".join(str(sentence.text).split())
            if words and words not in statements and states_something(sentence):
                statements.append(words)
    if not statements:
        return []
    vectors = embed_sentences([goal, *statements])
    if len(vectors) != len(statements) + 1:
        return None
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    nearness = matrix[1:] @ matrix[0]
    order = np.argsort(-nearness, kind="stable")[:at_most]
    return [statements[int(i)] for i in order]
