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

__all__ = ["held", "models_at", "parse"]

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
    if not words.strip():
        return ()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _parsed(words)
    return ()
