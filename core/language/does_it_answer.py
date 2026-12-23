"""Whether a sentence answers a question, by a small model that says only how well it does.

It was trained on questions and the sentences people had marked as answering them or not (``BEGAN_AS``). It gives one number for a
question and a sentence, so nothing it could make up can come out. Pointing at words (core/language/pointing_at_words.py) finds the
best words there are, even where nothing there answers: asked in what year Tesla started, it pointed at 2017 in a sentence on when a
factory opened. This says that sentence does not answer.

It is kept beside her other models and is never fetched while she runs.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.language.pointing_at_words import KeptReader, put_on_the_chip, read_with
from core.runtime.third_party_imports import importing_alone

__all__ = ["BEGAN_AS", "how_well_each_answers"]

BEGAN_AS = "cross-encoder/qnli-electra-base"
#: How many sentences are read together, and the most of one that is read, in pieces of words.
_TOGETHER, _LONGEST = 8, 192


def how_well_each_answers(question: str, sentences: Sequence[str]) -> list[float] | None:
    """How well each of ``sentences`` answers ``question``: above nothing where it does, below where it does not. None where there is
    no reader now. Not on the event loop: it may load."""
    return read_with(_ANSWERS, [(question, one) for one in sentences], _TOGETHER)


def _loaded(where: Path) -> Any:
    with importing_alone():
        import torch
        from transformers import AutoModelForSequenceClassification

    model, rows_of = put_on_the_chip(AutoModelForSequenceClassification, where, _TOGETHER, truncation=True, max_length=_LONGEST)

    def read(pairs: Sequence[tuple[str, str]]) -> list[float]:
        with torch.inference_mode():
            return model(**rows_of(pairs).to(model.device)).logits[:, 0].float().cpu().tolist()[:len(pairs)]

    return read


_ANSWERS = KeptReader("does-it-answer", "her library is searched and not read", loads=_loaded, lane_gb=0.7)
