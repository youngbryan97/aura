"""Loading a model of hers changes nothing for the ones already reading (core/utils/weights_in_full.py)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.utils.weights_in_full import held_at, in_full

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def a_model_kept_in_half(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.BertConfig(vocab_size=32, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    transformers.BertForSequenceClassification(config).to(torch.float16).save_pretrained(tmp_path)
    return tmp_path


def _precisions_the_process_was_put_at(monkeypatch, where, **how):
    import torch
    from transformers import AutoModelForSequenceClassification

    seen, really = [], torch.set_default_dtype
    monkeypatch.setattr(torch, "set_default_dtype", lambda to: (seen.append(to), really(to))[1])
    model = AutoModelForSequenceClassification.from_pretrained(where, local_files_only=True, **how)
    return seen, {weight.dtype for weight in model.parameters()}


def test_the_whole_process_goes_to_half_while_such_a_file_loads(monkeypatch, a_model_kept_in_half):
    """What the library does by itself. If this stops being so, the mend is no longer needed."""
    import torch

    seen, weights = _precisions_the_process_was_put_at(monkeypatch, a_model_kept_in_half)
    assert torch.float16 in seen and weights == {torch.float16}


def test_loaded_in_full_the_process_never_leaves_full_precision(monkeypatch, a_model_kept_in_half):
    import torch

    seen, weights = _precisions_the_process_was_put_at(monkeypatch, a_model_kept_in_half, **in_full())
    assert set(seen) <= {torch.float32} and weights == {torch.float32}


def test_weights_are_put_back_and_what_the_model_works_out_stays_in_full():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4)
    model.register_buffer("places", torch.arange(4, dtype=torch.float32))
    assert held_at(model, "bfloat16") is model
    assert {weight.dtype for weight in model.parameters()} == {torch.bfloat16}
    assert model.places.dtype == torch.float32


#: Loads a picture maker in half on purpose: in full it is 14 GB beside her cortex. It can still do this to a reader.
KNOWN_IN_HALF = {"core/skills/image_gen.py"}


def _loads_a_model(call: ast.Call) -> bool:
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    if name == "from_pretrained" and not isinstance(call.func, ast.Attribute):
        return False
    if name in {"CrossEncoder", "SentenceTransformer", "sentence_transformer_cls"}:
        return True
    if name != "from_pretrained":
        return False
    owner = ast.unparse(call.func.value).casefold()
    return not any(word in owner for word in ("tokenizer", "processor", "featureextractor", "config"))


def test_every_such_model_of_hers_is_loaded_in_full():
    found, wrong = set(), []
    for top in ("core", "interface", "skills"):
        for path in (ROOT / top).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if not any(word in text for word in ("from_pretrained", "CrossEncoder", "SentenceTransformer")):
                continue
            where = path.relative_to(ROOT).as_posix()
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Call) and _loads_a_model(node):
                    found.add(where)
                    if where not in KNOWN_IN_HALF and "in_full()" not in ast.unparse(node):
                        wrong.append(f"{where}:{node.lineno}")
    assert not wrong
    assert {"core/language/pointing_at_words.py", "core/memory/embedding_model.py", *KNOWN_IN_HALF} <= found


def test_a_lazy_package_is_asked_for_a_name_by_one_thread_at_a_time(monkeypatch):
    """Such a package imports what it holds when it is asked for it. Two readers starting together, 22 December 2026: one
    got "cannot import name 'logging' from 'huggingface_hub'", and stayed absent for as long as the process lived."""
    import sys
    import threading
    import time
    from types import ModuleType

    from core.runtime.third_party_imports import import_attribute_serialized

    inside, most = [0], [0]

    class Lazy(ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            inside[0] += 1
            most[0] = max(most[0], inside[0])
            time.sleep(0.02)
            inside[0] -= 1
            return name

    monkeypatch.setitem(sys.modules, "a_lazy_package", Lazy("a_lazy_package"))
    threads = [threading.Thread(target=import_attribute_serialized, args=("a_lazy_package", f"part{n}")) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most[0] == 1
