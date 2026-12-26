"""Prompts of different lengths, decoded as one group, come out as each does alone.

LIVE 26 December 2026: her model alone was asked eight questions at a time. mlx-lm filled the shorter prompts up to the longest and
read the filler into the running state of three layers in four.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_map  # noqa: E402
from mlx_lm.models import qwen3_5  # noqa: E402
from mlx_lm.models.cache import ArraysCache, make_prompt_cache  # noqa: E402

from core.brain.llm.prompt_cache import read_each_prompt_to_its_own_length  # noqa: E402

pytestmark = pytest.mark.unit

#: The build of her model in small: a running state in every layer but the last, heads as wide as hers.
SMALL = {"model_type": "qwen3_5_text", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4,
         "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6, "vocab_size": 300, "max_position_embeddings": 512,
         "linear_num_value_heads": 2, "linear_num_key_heads": 2, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
         "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "tie_word_embeddings": False}


def test_a_group_is_told_where_each_prompt_ends():
    read_each_prompt_to_its_own_length()
    group = ArraysCache.merge([ArraysCache(2), ArraysCache(2)])
    group.prepare(lengths=[1, 3])
    assert group.make_mask(3).tolist() == [[True, False, False], [True, True, True]]
    group.advance(2)
    assert group.make_mask(1).tolist() == [[False], [True]]


def test_what_is_filled_up_on_the_left_is_still_passed_over():
    read_each_prompt_to_its_own_length()
    assert ArraysCache(2, left_padding=[2, 0]).make_mask(3).tolist() == [[False, False, True], [True, True, True]]
    assert ArraysCache(2).make_mask(3) is None


def test_the_first_word_after_a_short_prompt_in_a_group_is_the_one_it_has_alone():
    from mlx_lm.generate import PromptProcessingBatch

    read_each_prompt_to_its_own_length()
    mx.random.seed(3)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": SMALL}))
    # Weights this large let what is wrongly read show in what is said: 13 to 115 per cent off without the mend, under one per cent with it.
    model.update(tree_map(lambda weight: weight * (4 if weight.ndim > 1 else 1), model.parameters()))
    mx.eval(model.parameters())
    prompts = [[(7 * turn + 31 * at) % 290 + 5 for at in range(length)] for turn, length in enumerate((5, 17, 40, 90))]
    group = PromptProcessingBatch(model, list(range(4)), [make_prompt_cache(model) for _ in prompts])
    group.prompt([prompt[:-1] for prompt in prompts])
    together = model(mx.array([prompt[-1:] for prompt in prompts]), cache=group.prompt_cache)[:, -1]
    for said, prompt in zip(together, prompts, strict=True):
        cache = make_prompt_cache(model)
        model(mx.array([prompt[:-1]]), cache=cache)
        alone = model(mx.array([prompt[-1:]]), cache=cache)[0, -1]
        assert float(mx.max(mx.abs(said - alone)) / mx.max(mx.abs(alone))) < 0.03


def test_the_harness_reads_them_so(monkeypatch):
    """The two ways her harness decodes a group both see to it before a prompt is read."""
    import core.brain.llm.prompt_cache as kept
    from tools import g12_batched

    seen = []
    monkeypatch.setattr(kept, "read_each_prompt_to_its_own_length", lambda: seen.append(True))
    g12_batched._decode_token_groups(object(), SimpleNamespace(eos_token_ids=[0]), [], max_tokens=1, width=2, on_finish=None)
    assert g12_batched.decode_batch(object(), SimpleNamespace(eos_token_ids=[0]), [], max_tokens=1) == []
    assert seen == [True, True]
