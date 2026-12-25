"""Her reader of what follows from what reads a pair of sentences once, and forgets with the model it read them by.

23 December 2026: a reply of 1,846 short sentences was held against her record twice, 105 seconds each time.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from core.epistemics import what_her_record_refutes as refutes

_LOAD_READER = refutes._reader


@pytest.fixture
def readings(monkeypatch):
    torch = pytest.importorskip("torch")
    made: list[int] = []

    class Model:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def eval(self):
            return self

        def to(self, _device):
            return self

        def __call__(self, **pair):
            made.append(1)
            return SimpleNamespace(logits=torch.tensor([[0.0, 1.0, float(len(pair["said"]))]]))

    class Batch(dict):
        def to(self, _device):
            return self

    class Tokenizer:
        model_max_length = 512

        def num_special_tokens_to_add(self, pair=False):
            return 3 if pair else 2

        def __call__(self, *texts, **_how):
            return Batch(said=texts[-1])

    monkeypatch.setattr(refutes, "_LOADED", {})
    monkeypatch.setattr(refutes, "_admitted", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda *_a, **_k: Model()),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: Tokenizer()),
    ))
    return made


def test_a_pair_is_read_once_and_another_is_read_too(readings):
    read = _LOAD_READER()
    assert [read("I ran it.", "It ran."), read("I ran it.", ""), read("I ran it.", "It ran.")] == ["contradiction", "neutral", "contradiction"]
    assert len(readings) == 2
    read("It ran.", "I ran it.")
    assert len(readings) == 3, "the two sentences the other way round are another pair"


def test_what_was_read_goes_with_the_model(readings):
    _LOAD_READER()("I ran it.", "It ran.")
    refutes._LOADED.clear()
    _LOAD_READER()("I ran it.", "It ran.")
    assert len(readings) == 2
