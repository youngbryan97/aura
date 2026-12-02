"""Rendering is an explicit skill with its own input contract."""
from __future__ import annotations

from pathlib import Path

from core.skills.manim_renderer import ManimInput

_SOURCE = '''
from manim import Scene, Text


class SeventeenPercent(Scene):
    def construct(self):
        self.add(Text("17% of 4280 = 727.6"))
'''


def test_the_renderer_is_called_with_what_its_input_declares() -> None:
    """The fields the skill requires, built from what the generator returned."""
    source, scene = _SOURCE, "SeventeenPercent"
    params = ManimInput(python_code=source, scene_name=scene, quality="l")
    assert params.scene_name == "SeventeenPercent"
    assert "class SeventeenPercent(Scene)" in params.python_code


def test_explanation_rendering_cannot_start_a_process():
    body = Path("core/phases/response_generation_unitary.py").read_text(encoding="utf-8")
    assert "_launch_a_manim_render" not in body
    assert "rendering a visual animation" not in body
