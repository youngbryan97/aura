"""A proposed span must correspond to words in their written order."""
from itertools import product
from types import SimpleNamespace

import pytest

from core.language.pointing_at_words import Pointed


def test_end_before_start_cannot_turn_silence_into_an_answer():
    read = Pointed(((0, 1), (1, 4)), (-12.0, 9.0), (10.0, -12.0), 1.0)
    assert read.of(0, 4) == read.best()[0] == -3.0
    assert read.of(4, 4) == read.of(4, 5) == float("-inf")


def test_scores_match_all_ordered_subspans():
    spans = ((0, 1), (1, 3), (4, 6))
    for scores in product((-2.0, 1.0), repeat=6):
        read = Pointed(spans, scores[:3], scores[3:], 0.5)
        for start in range(7):
            for end in range(start + 1, 7):
                inside = [i for i, (a, b) in enumerate(spans) if a < end and b > start]
                exact = max((read.starts[i] + read.ends[j] - read.nowhere for i in inside for j in inside if i <= j),
                            default=float("-inf"))
                assert read.of(start, end) == exact


@pytest.mark.parametrize(("architecture", "device"), [("deberta-v2", "cpu"), ("electra", "mps")])
def test_reader_selects_the_device_before_moving_weights(monkeypatch, tmp_path, architecture, device):
    import torch
    from transformers import AutoTokenizer

    from core.language.pointing_at_words import put_on_the_chip

    moved = []
    tokenization = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    class Weights:
        config = SimpleNamespace(model_type=architecture)

        def eval(self):
            return self

        def to(self, target):
            moved.append(target)
            return self

    def tokenize(first, second, **options):
        tokenization.append((first, second, options))
        return options

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenize)
    loader = SimpleNamespace(from_pretrained=lambda *a, **k: Weights())
    _, batch = put_on_the_chip(loader, tmp_path, 2)
    batch([("request", "text")])
    assert moved == [device]
    first, second, options = tokenization[0]
    batch_size = 2 if device == "mps" else 1
    assert first == ["request"] * batch_size and second == ["text"] * batch_size
    assert ("pad_to_multiple_of" in options) == (device == "mps")
