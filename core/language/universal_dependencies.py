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

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.UniversalDependencies")

__all__ = ["held", "models_at", "parse"]

#: What is run: words and sentences, their parts of speech and forms, their lemmas, and the parse.
_RUN = "tokenize,mwt,pos,lemma,depparse"
_LOCK = checked_lock("universal_dependencies.parser")
_HELD: dict[str, Any] = {}


def models_at() -> Path:
    """Where the models are read from."""
    return Path(os.environ.get("AURA_UD_MODELS") or Path.home() / ".aura" / "models" / "stanza")


def _loaded() -> Any | None:
    with _LOCK:
        if "parser" not in _HELD:
            parser = None
            try:
                import stanza

                parser = stanza.Pipeline("en", dir=str(models_at()), processors=_RUN, use_gpu=False, verbose=False,
                                         download_method=None)
            except (ImportError, OSError, ValueError, RuntimeError, KeyError) as why:
                from core.runtime.errors import record_degradation

                record_degradation("language.universal_dependencies", why, severity="warning",
                                   action=f"no steps are read from what she is told; models looked for at {models_at()}",
                                   enforce_failure_policy=False)
            _HELD["parser"] = parser
        return _HELD["parser"]


def held() -> bool:
    """Whether the parser is loaded already, loading nothing."""
    return "parser" in _HELD


def _in_hand() -> bool:
    """Whether the parser is loaded, loading it here first where a load holds nothing still; on a thread running an
    event loop it is loaded behind the loop, and not here (core/runtime/executors.py)."""
    if held():
        return True
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _loaded() is not None
    from core.runtime.executors import behind_the_loop

    return behind_the_loop("universal_dependencies.parser", _loaded)


@lru_cache(maxsize=256)
def _parsed(text: str) -> tuple[Any, ...]:
    parser = _loaded()
    if parser is None:
        return ()
    with _LOCK:
        try:
            return tuple(parser(text).sentences)
        except (ValueError, RuntimeError, IndexError) as why:
            logger.debug("not parsed (%s)", type(why).__name__)
            return ()


def parse(text: str) -> tuple[Any, ...]:
    """The sentences of ``text``, each parsed (stanza's Sentence: its words with id, head, deprel, upos, xpos, feats,
    lemma, and their place in ``text``). () where there is no parser, or it is still loading and this is the event loop
    asking. A reader must not change what it is given: the same text gives the same objects back."""
    words = str(text or "")
    if not words.strip() or not _in_hand() or _HELD.get("parser") is None:
        return ()
    return _parsed(words)
