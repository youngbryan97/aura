"""A model's size read from its name stands alone in the name: "1.7b" is not "7b" (core/brain/llm/model_artifact_profile.py).

LIVE 29 November 2026 her reflex, Qwen3-1.7B-4bit, measured 1.7B parameters and was named 7b-class at every boot: the
name's "7b" was read off the end of "1.7b", and a warning said a spoofed or renamed artifact might be in her lanes.
"""
from __future__ import annotations

import pytest

from core.brain.llm.model_artifact_profile import _class_from_path_tokens

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("path", "named"), [
    ("/models/Qwen3-1.7B-4bit", "small"),
    ("/models/Qwen3.5-0.8B-8bit", "small"),
    ("/models/Qwen2.5-7B-Instruct-4bit", "7b"),
    ("/models/qwen-14b", "14b"),
    ("/models/Qwen2.5-32B-Instruct", "32b"),
    ("/models/Qwen2.5-72B", "72b"),
])
def test_a_size_is_read_only_where_it_stands_alone(path: str, named: str) -> None:
    assert _class_from_path_tokens(path) == named
