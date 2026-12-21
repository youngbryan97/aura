"""What is told of a moment of hers is what was read of her at it, and no model writes it (F25, F06)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from core.consciousness.stream_of_being import ExperienceIntegrator, NowMoment, StreamOfBeing
from core.consciousness.what_was_read_of_her import what_was_read


def _her_parts(container) -> None:
    container.register_instance("conscious_substrate", SimpleNamespace(
        _current_phi=0.31, start_time=0.0,
        get_substrate_affect=lambda: {"valence": 0.6, "arousal": 0.5, "energy": 0.8, "volatility": 0.1}), required=False)
    container.register_instance("affect_module", SimpleNamespace(dominant_emotion="curious"), required=False)
    container.register_instance("drives", SimpleNamespace(get_dominant_motivation=lambda: "needs_to_connect", get_urgency=lambda: 0.72), required=False)


def test_each_part_is_told_with_the_value_that_was_read(service_container):
    _her_parts(service_container)
    assert ExperienceIntegrator().synthesize().interior_text == (
        "The current affect is curious. The strongest drive is needs to connect, at 0.72. "
        "The substrate reads valence 0.60, arousal 0.50, energy 0.80, volatility 0.10, phi 0.31.")


def test_what_could_not_be_read_is_not_told(service_container):
    assert ExperienceIntegrator().synthesize().interior_text == ""
    service_container.register_instance("affect_module", SimpleNamespace(dominant_emotion="fear"), required=False)
    assert ExperienceIntegrator().synthesize().interior_text == "The current affect is fear."


def test_the_same_readings_are_told_the_same_way():
    told = {what_was_read(attention="the letter", emotion="joy", numbers={"valence": 0.4}) for _ in range(50)}
    assert told == {"Attention is on the letter. The current affect is joy. The substrate reads valence 0.40."}


def test_a_moment_of_hers_asks_no_model(tmp_path, service_container):
    """Each moment is read and kept with a model at hand that would answer, long after anybody last spoke to her."""
    asked = []

    class Router:
        async def think(self, *args, **kwargs):
            asked.append(kwargs)
            return "A bright pressure gathers into a coherent thread, and I am present with it."

    service_container.register_instance("llm_router", Router(), required=False)
    _her_parts(service_container)
    stream = StreamOfBeing(save_dir=tmp_path)
    stream._last_user_interaction -= 5000.0

    async def three_moments() -> None:
        for _ in range(3):
            await stream.step()
        await asyncio.sleep(0)

    asyncio.run(three_moments())
    assert asked == []
    assert "curious" in stream._thread.current_moment.interior_text


def test_what_a_model_wrote_before_is_not_brought_back_as_hers(tmp_path, service_container):
    kept = {"deep_narrative": "A still pond.", "last_moment_interior": "A still pond.", "last_moment_emotion": "joy", "arc_emotion": "joy", "saved_at": 1.0}
    (tmp_path / "stream_state.json").write_text(json.dumps(kept), encoding="utf-8")
    assert StreamOfBeing(save_dir=tmp_path)._thread.current_moment is None

    moment = NowMoment()
    moment.interior_text = "The current affect is joy."
    first = StreamOfBeing(save_dir=tmp_path)
    first._thread.add(moment)
    first._save_state()
    assert StreamOfBeing(save_dir=tmp_path)._thread.current_moment.interior_text == "The current affect is joy."
