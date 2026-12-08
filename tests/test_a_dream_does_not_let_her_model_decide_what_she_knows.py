"""A dream keeps nothing her model wrote as something she knows (core/sleep/dreamer_v2.py).

Until 7 December 2026 the dream put two random rows of her knowledge graph to her model and kept what it wrote as an
insight she held at 0.8. What her graph could say itself was measured that day and told linked pairs from unlinked ones
no better than chance, so the dream now says that it cannot yet find a connection.
"""

from __future__ import annotations

import pytest


class _Brain:
    def __init__(self):
        self.asked = []

    async def think(self, prompt, **kwargs):
        self.asked.append(prompt)
        return type("T", (), {"content": "A deep and universal insight connecting both."})()


class _Graph:
    def __init__(self):
        self.added = []
        self.read = 0

    def add_knowledge(self, **kwargs):
        self.added.append(kwargs)

    def _get_conn(self):
        self.read += 1
        raise AssertionError("the dream read her knowledge graph")


@pytest.mark.asyncio
async def test_a_dream_asks_her_model_nothing_and_keeps_nothing():
    from core.sleep.dreamer_v2 import DreamerV2

    brain, graph = _Brain(), _Graph()
    went = await DreamerV2(brain=brain, knowledge_graph=graph).dream()

    assert went == {"dreamed": False, "reason": "connection_finding_not_built"}
    assert brain.asked == []
    assert graph.added == []
    assert graph.read == 0


def test_the_random_sampler_is_gone():
    from core.sleep.dreamer_v2 import DreamerV2

    assert not hasattr(DreamerV2, "_get_random_nodes")
