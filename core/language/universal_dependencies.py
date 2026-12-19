"""English parsed by Universal Dependencies, for a reader that needs what her shared parse gets wrong.

Her shared parse (english_grammar.py) is spaCy's, learned from news and the like, where hardly a sentence tells its
reader to do something. It reads a run of steps as something else: "please open Notes, then write down three things"
as Notes doing the writing, and "Open the settings" after a lowercase "please" as an adjective. Stanza's English parse is
learned from the Universal Dependencies treebanks, whose web text (reviews, emails, answers, how-tos) is full of steps,
and it marks each verb's mood and each pronoun's person: an act put to the reader is read off the parse.

The models are read from disk and never fetched while she runs: ``AURA_UD_MODELS``, else ~/.aura/models/stanza. Where
they or the package are missing, nothing is parsed, a reader of it reads nothing, and the degradation is recorded. To
put them on a host (326 MB):

    python -c "import stanza; stanza.download('en', model_dir='$HOME/.aura/models/stanza',
               processors='tokenize,mwt,pos,lemma,depparse')"
"""
from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import Future
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.UniversalDependencies")

__all__ = ["as_spacy", "held", "models_at", "parse", "prewarm"]

#: What is run: words and sentences, their parts of speech and forms, their lemmas, and the parse.
_RUN = "tokenize,mwt,pos,lemma,depparse"
_LOAD_LOCK = checked_lock("universal_dependencies.load")
_PARSE_LOCK = checked_lock("universal_dependencies.parser")
_HELD: dict[str, Any] = {}
_pending: Future[Any] | None = None


def models_at() -> Path:
    """Where the models are read from."""
    return Path(os.environ.get("AURA_UD_MODELS") or Path.home() / ".aura" / "models" / "stanza")


def _loaded() -> Any | None:
    global _pending
    with _LOAD_LOCK:
        if "parser" in _HELD:
            return _HELD["parser"]
        other = _pending
        if other is None:
            _pending = loading = Future()
    if other is not None:
        return other.result()
    try:
        parser = _load_pipeline()
    except BaseException as exc:
        with _LOAD_LOCK:
            _pending = None
        loading.set_exception(exc)
        raise
    with _LOAD_LOCK:
        _HELD["parser"] = parser
        _pending = None
    loading.set_result(parser)
    return parser


def _load_pipeline() -> Any | None:
    try:
        import stanza

        return stanza.Pipeline("en", dir=str(models_at()), processors=_RUN, use_gpu=False, verbose=False,
                               download_method=None)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as why:
        from core.runtime.errors import record_degradation

        record_degradation("language.universal_dependencies", why, severity="warning",
                           action=f"no steps are read from what she is told; models looked for at {models_at()}",
                           enforce_failure_policy=False)
        return None


def held() -> bool:
    """Whether the parser is loaded already, loading nothing."""
    return _HELD.get("parser") is not None


def prewarm() -> bool:
    """Load the installed parser from an off-loop dependency warmup."""
    return is_worker_thread() and _loaded() is not None


@lru_cache(maxsize=256)
def _parsed(text: str) -> tuple[Any, ...]:
    parser = _loaded()
    if parser is None:
        return ()
    with _PARSE_LOCK:
        try:
            return tuple(parser(text).sentences)
        except (ValueError, RuntimeError, IndexError) as why:
            logger.debug("not parsed (%s)", type(why).__name__)
            return ()


def parse(text: str) -> tuple[Any, ...]:
    """The sentences of ``text``, each parsed (stanza's Sentence: its words with id, head, deprel, upos, xpos, feats,
    lemma, and their place in ``text``). A running event loop must call this through a worker so inference and
    serialization cannot stall that loop. A reader must not change the cached result."""
    words = str(text or "")
    return _parsed(words) if words.strip() and is_worker_thread() else ()


def is_worker_thread() -> bool:
    """Whether this thread can run the parser without blocking an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return True
    return False


#: UD relations by the name spaCy's English parsers give the same relation; what UD hangs a preposition from, spaCy hangs
#: from the preposition, and ``as_spacy`` turns those round.
_AS_SPACY = {"nsubj": "nsubj", "nsubj:pass": "nsubjpass", "csubj": "csubj", "obj": "dobj", "iobj": "dative", "obl:npmod": "npadvmod",
             "obl:tmod": "npadvmod", "nmod:tmod": "npadvmod", "nmod:npmod": "npadvmod", "nmod:poss": "poss", "amod": "amod",
             "advmod": "advmod", "advcl": "advcl", "acl": "acl", "acl:relcl": "relcl", "conj": "conj", "cc": "cc", "det": "det",
             "det:predet": "predet", "compound": "compound", "compound:prt": "prt", "flat": "compound", "fixed": "compound",
             "xcomp": "xcomp", "ccomp": "ccomp", "mark": "mark", "aux": "aux", "aux:pass": "auxpass", "cop": "cop",
             "root": "ROOT", "punct": "punct", "nummod": "nummod", "appos": "appos", "parataxis": "parataxis", "expl": "expl",
             "discourse": "intj", "vocative": "npadvmod", "obl": "npadvmod", "nmod": "npadvmod", "case": "case",
             "cc:preconj": "preconj"}


def as_spacy(text: str, vocab: Any, *, exact_text: bool = False) -> Any | None:
    """``text`` as Stanza parses it, made a spaCy document labelled as spaCy's English parsers label theirs, for a reader
    written on those labels; None where it is not parsed here (no models, or called on a running event loop).

    MEASURED 7 December 2026 on 28 requests for games written that evening before either was run on them, through her world
    reading end to end (core/making/what_a_game_is_made_of.py): the games made from this parse held 50 of the 55 things
    asked for, each rightly to be had or to harm, and those from spaCy's large parse 43. "A little hedgehog runs through a
    garden collecting strawberries" is "through a garden" and "collecting strawberries" here, and "a garden collecting
    strawberries" in all three of spaCy's."""
    from spacy.tokens import Doc

    sentences = parse(text)
    if not sentences:
        return None
    words: list[str] = []
    spaces: list[bool] = []
    tags: list[str] = []
    pos: list[str] = []
    morphs: list[str] = []
    lemmas: list[str] = []
    heads: list[int] = []
    deps: list[str] = []
    starts: list[bool] = []
    indices: list[int] = []
    cursor = 0

    def preserve_gap(gap: str) -> None:
        # A spaCy space flag holds one ASCII space. Keep any remaining
        # whitespace as a token so masked clauses and literals keep offsets.
        if words and gap.startswith(" "):
            spaces[-1] = True
            gap = gap[1:]
        if gap:
            starts.append(not words)
            words.append(gap)
            spaces.append(False)
            tags.append("_SP")
            pos.append("SPACE")
            morphs.append("")
            lemmas.append(gap)
            heads.append(max(0, len(indices) - 1))
            deps.append("dep")

    for sentence in sentences:
        base, said = len(indices), sentence.words
        for n, word in enumerate(said):
            after = said[n + 1] if n + 1 < len(said) else None
            end, begins = getattr(word, "end_char", None), getattr(after, "start_char", None)
            if exact_text:
                start = cursor
                while start < len(text) and text[start].isspace():
                    start += 1
                if not text.startswith(word.text, start):
                    return None
                preserve_gap(text[cursor:start])
                cursor = start + len(word.text)
            indices.append(len(words))
            starts.append(n == 0 and (base > 0 or not starts))
            words.append(word.text)
            spaces.append(not exact_text and (after is None or (
                end is not None and begins is not None and begins > end
            )))
            tags.append(word.xpos or "")
            pos.append(word.upos or "X")
            morphs.append(word.feats or "")
            lemmas.append(word.lemma or word.text)
            heads.append(base + word.head - 1 if word.head else base + n)
            deps.append(_AS_SPACY.get(word.deprel, _AS_SPACY.get(word.deprel.split(":")[0], "dep")))
    if exact_text:
        trailing = text[cursor:]
        if trailing and not trailing.isspace():
            return None
        preserve_gap(trailing)
        heads = [indices[index] for index in heads]
    # What is said of what a doing is done to, or of whoever does it, is no clause of its own ("move a paddle left and right",
    # "left" an xcomp in UD): spaCy has it as an object's predicate, or one of the subject's where there is no object.
    punctuation_by_head: dict[int, list[int]] = {}
    for i, dep in enumerate(deps):
        if dep == "xcomp" and pos[i] not in {"VERB", "AUX"}:
            deps[i] = "oprd" if any(deps[j] == "dobj" and heads[j] == heads[i] for j in range(len(deps))) else "acomp"
        # "Not" is negative by one feature and "never" by the other.
        if dep == "advmod" and {"Polarity=Neg", "PronType=Neg"} & set(morphs[i].split("|")):
            deps[i] = "neg"
        if dep == "punct":
            punctuation_by_head.setdefault(heads[i], []).append(i)
    for i, dep in enumerate(deps):
        if dep != "case":
            continue
        noun = heads[i]
        if noun != i and deps[noun] == "npadvmod":
            governor = heads[noun]
            heads[i], deps[i] = governor, "prep"
            heads[noun], deps[noun] = i, "pobj"
            # A delimiter before the whole phrase belongs outside its
            # object. Keeping it under the object leaves a hole at the
            # preposition and prevents readers from taking the exact span.
            for punctuation in punctuation_by_head.get(noun, ()):
                if punctuation < i:
                    heads[punctuation] = governor
        else:
            deps[i] = "prep" if pos[i] == "ADP" else "case"
    try:
        document = Doc(vocab, words=words, spaces=spaces, tags=tags, pos=pos, morphs=morphs, lemmas=lemmas,
                       heads=heads, deps=deps, sent_starts=starts)
        return document if not exact_text or document.text == text else None
    except (ValueError, KeyError) as why:
        logger.debug("not made a spaCy document (%s)", type(why).__name__)
        return None
