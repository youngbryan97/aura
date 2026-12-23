"""The dependency parse of English that her readers of grammar share.

Who is to act in a sentence (what_she_is_asked_to_do), and which words only introduced an address that was taken out
(core/intent/opaque_spans.py), are read from the same parse: one model, loaded once, warmed at boot with her other
readers so no turn pays for the load.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.EnglishGrammar")

__all__ = ["LARGE", "PARSER", "held", "indefinite_article", "parse", "plural", "prepositional_complements",
           "prepositions_left_without_object", "prewarm_binding_grammars", "prewarm_english_grammar", "whole"]

#: The parse that reads it. The small English model read "Beat Stockfish at chess for me" as a name ("Beat
#: Stockfish"); the medium one reads it as an imperative, and got all 39 sentences of the asked-or-talk test set right.
PARSER = "en_core_web_md"
#: The large English model, for a reader it reads better for, asked for by name (``parse(text, LARGE)``). On 56 requests for
#: games written apart from her readers (4 December 2026), what is met in each was found 94 times in 101 by the large one and 84
#: by the medium, and how the player moves read right 49 times against 45, in the same 1 ms a sentence. It is no better for
#: everyone: given to every reader of grammar it read 32 of the 34 sentences of what_a_sentence_asks's held-out set the
#: medium one reads, and each of four other readers got a sentence of its tests wrong. Her reader of what an exchange is about
#: loads it for the names in it and is given this one (``whole``), so it is held once.
LARGE = "en_core_web_lg"
UNIVERSAL = "universal_dependencies"
_BINDING_PARSER: ContextVar[str] = ContextVar("binding_parser", default=PARSER)
#: Where a model is not installed, the next that is.
_OR = {PARSER: "en_core_web_sm", LARGE: PARSER}
#: What a parse here does not run: names are read only by whoever asks for them (``whole``).
_NOT_RUN = ("ner",)
_LOCK = checked_lock("english_grammar.parser")
_HELD: dict[str, Any] = {}
_LOADING: dict[str, Future[Any]] = {}


def prepositional_complements(relation: Any) -> tuple[Any, ...]:
    """Read dependency roles without using POS tags to classify their content."""
    return tuple(word for word in relation.children if word.dep_ in {"pobj", "pcomp"})


def fronted_preposition(act: Any, *, governor: Any | None = None) -> Any | None:
    """Read the complete prepositional phrase before a comma and an act."""
    if act.i <= act.sent.start + 1 or act.doc[act.i - 1].text != ",":
        return None
    delimiter = act.doc[act.i - 1]
    prefix = set(act.doc[act.sent.start:delimiter.i])
    head = act if governor is None else governor
    phrases = [child for child in head.children
               if child.dep_ == "prep" and set(child.subtree) - {delimiter} == prefix]
    return phrases[0] if len(phrases) == 1 else None


def proves_nominal_operand(
    text: str, *, parsers: tuple[str, ...] = (PARSER, LARGE, UNIVERSAL),
) -> bool:
    """Check a bounded operand in grammatical positions that preserve a nominal."""
    for parser in parsers:
        for frame in ("The subject is ", "The "):
            document = parse(frame + text, parser)
            if document is None or len(tuple(document.sents)) != 1:
                continue
            words = tuple(word for word in document if word.idx >= len(frame) and not word.is_space)
            heads = [word for word in words if word.head == word or word.head.idx < len(frame)]
            if len(heads) != 1 or heads[0].pos_ not in {"NOUN", "PROPN"}:
                continue
            head, = heads
            if (head.dep_ in {"ROOT", "attr", "acomp"} and words[0].idx == len(frame)
                    and words[-1].idx + len(words[-1].text) == len(frame) + len(text)
                    and all(word == head or word.dep_ in {"compound", "amod", "det", "poss", "nummod"}
                            for word in words)
                    and set(words) == {word for word in head.subtree if word.idx >= len(frame) and not word.is_space}):
                return True
    return False


@contextmanager
def binding_parser(name: str) -> Iterator[None]:
    """Run one synchronous binding pass with an alternate default parser."""
    token = _BINDING_PARSER.set(name)
    try:
        yield
    finally:
        _BINDING_PARSER.reset(token)


def _loaded(name: str) -> Any | None:
    """Load one parser once without making other readers wait for its disk I/O."""
    with _LOCK:
        if name in _HELD:
            return _HELD[name]
        other = _LOADING.get(name)
        if other is None:
            _LOADING[name] = loading = Future()
    if other is not None:
        return other.result()
    try:
        loaded = _load_parser(name)
    except BaseException as exc:
        with _LOCK:
            _LOADING.pop(name)
        loading.set_exception(exc)
        raise
    with _LOCK:
        _HELD[name] = loaded
        _LOADING.pop(name)
    loading.set_result(loaded)
    return loaded


def _load_parser(name: str) -> Any | None:
    try:
        import spacy

        return spacy.load(name)
    except (ImportError, OSError) as why:
        logger.info("English is not parsed with %s (%s)", name, why)
    fallback = _OR.get(name)
    return _loaded(fallback) if fallback is not None else None


def _parser() -> Any | None:
    return _loaded(PARSER)


def whole() -> Any | None:
    """The large model, with every part of it to be run, names as well: for a reader that needs what a parse here leaves out.
    None where there is none."""
    return _loaded(LARGE)


#: "Don\u2019t" with the apostrophe a Mac or a phone puts in it, which her grammars did not learn from.
_CURLY_NOT = re.compile("(?<=n)[\u2019\u02bc](?=t\\b)", re.IGNORECASE)


def _as_typed(read: Any, text: str) -> Any:
    """``read``, the parse of ``text`` with another apostrophe in its "n\u2019t", with every word as it was typed."""
    from spacy.tokens import Doc

    words = list(read)
    typed = Doc(
        read.vocab, words=[text[word.idx:word.idx + len(word.text)] for word in words], spaces=[bool(word.whitespace_) for word in words],
        tags=[word.tag_ for word in words], pos=[word.pos_ for word in words], morphs=[str(word.morph) for word in words],
        lemmas=[word.lemma_ for word in words], heads=[word.head.i for word in words], deps=[word.dep_ for word in words],
    )
    for word, as_read in zip(typed, words, strict=True):
        word.norm_ = as_read.norm_
    return typed


@lru_cache(maxsize=512)
def _parsed(text: str, name: str = PARSER) -> Any | None:
    """The parse of ``text``. "N\u2019t" is read with the apostrophe her grammars know: until 19 December 2026 "don\u2019t" was an order to
    them for 9 acts of 40, and "you mustn\u2019t" for 33. Only there: with the one in "Alex\u2019s voice at rate 95" changed as well,
    the rate was read as the voice's."""
    if (straight := _CURLY_NOT.sub("'", text)) != text:
        read = _parsed(straight, name)
        return _as_typed(read, text) if read is not None else None
    if name == UNIVERSAL:
        from core.language.universal_dependencies import as_spacy

        base = _parser()
        return as_spacy(text, base.vocab, exact_text=True) if base is not None else None
    parse_with = _loaded(name)
    if parse_with is None:
        return None
    try:
        left_out = [n for n in _NOT_RUN if n in getattr(parse_with, "pipe_names", ())]
        return parse_with(text, disable=left_out) if left_out else parse_with(text)
    except (ValueError, RuntimeError) as why:
        logger.debug("not parsed (%s)", why)
        return None


def _in_hand(name: str = PARSER) -> bool:
    """Whether the parser is loaded, loading it here first where a load holds nothing still.

    On a thread running an event loop the load goes behind the loop (core/runtime/executors.py) and the answer is
    False until it is in. LIVE 28 November 2026, as she booted, the seeding of her beliefs reached a reader of grammar
    before the warm-up did, and spaCy loaded on the loop: 2290 ms with nothing else moving."""
    if name in _HELD:
        return True
    from core.runtime.executors import behind_the_loop

    return behind_the_loop("english_grammar.parser" if name == PARSER else f"english_grammar.{name}", lambda: _loaded(name))


def held(name: str | None = None) -> bool:
    """Whether the parser is loaded already, loading nothing."""
    name = name or _BINDING_PARSER.get()
    if name == UNIVERSAL:
        from core.language.universal_dependencies import held as universal_held

        return universal_held()
    return name in _HELD


def parse(text: str, name: str | None = None) -> Any | None:
    """The parse of ``text`` by the model of that name (``PARSER`` or ``LARGE``), or None when there is no parser, or when it is
    still loading and this is the event loop asking. A reader must not change the parse it is given: the same text gives the
    same object back."""
    words = str(text or "")
    name = name or _BINDING_PARSER.get()
    if not words.strip():
        return None
    if name == UNIVERSAL:
        from core.language.universal_dependencies import is_worker_thread

        return _parsed(words, name) if is_worker_thread() else None
    if not _in_hand(name):
        return None
    return _parsed(words, name)


@lru_cache(maxsize=1)
def _inflector() -> Any:
    import inflect

    return inflect.engine()


@lru_cache(maxsize=4096)
def plural(noun: str) -> str:
    """``noun`` as more than one of it is said in English: "men", "geese", "sheep". A name of more than one word is made
    plural on its head, the last word: "silver generals", where the inflector gives "silvers general" as it gives
    "attorneys general"."""
    *before, head = str(noun).split() or [""]
    return " ".join([*before, str(_inflector().plural_noun(head))]) if head else str(noun)


@lru_cache(maxsize=4096)
def indefinite_article(noun: str) -> str:
    """The indefinite article English puts before ``noun``, by how its first word is said: "an intersection", "a
    unit", "an hour"."""
    said = str(noun).strip()
    return str(_inflector().a(said)).split(" ", 1)[0] if said else "a"


def prepositions_left_without_object(text: str, gaps: tuple[int, ...]) -> list[tuple[int, int]]:
    """The character spans of prepositions in ``text`` that end right before one of ``gaps`` (offsets where an address
    was taken out) and are left with no object: "how are you doing? at" once "/private/tmp/..." is gone. A word that
    only introduced an address means nothing without it, and a reader of meaning reads it as part of the sentence.
    [] when there is no parser."""
    doc = parse(text)
    if doc is None:
        return []
    spans: list[tuple[int, int]] = []
    for gap in gaps:
        before = [t for t in doc if t.idx + len(t.text) <= gap]
        if not before:
            continue
        word = before[-1]
        end = word.idx + len(word.text)
        if text[end:gap].strip():
            continue
        if word.pos_ == "ADP" and not any(c.dep_ in ("pobj", "pcomp", "obj") for c in word.children):
            spans.append((word.idx, end))
    return spans


def prewarm_english_grammar() -> bool:
    """Load the parser now, off the event loop, so the first turn read for its grammar does not pay for it."""
    return _parser() is not None


def prewarm_binding_grammars() -> tuple[str, ...]:
    """Load the same shared parsers used by registered binding and report what loaded."""
    from core.language.universal_dependencies import is_worker_thread, prewarm

    if not is_worker_thread() or not prewarm_english_grammar():
        return ()
    ready = [PARSER]
    alternate = whole()
    if alternate is not None and alternate is not _parser():
        ready.append(LARGE)
    if prewarm():
        ready.append(UNIVERSAL)
    return tuple(ready)
