"""Her model's own state as it wrote something is kept with what came of it (core/consciousness/her_model_state.py).

The second step of coupling her model's state to the rest of her mind, after the review of 29 November 2026: a reading of
that state is worth what it tells of how her work comes out, and only her work's outcomes can teach it that. Nothing kept
her model's state beside an outcome before this.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from core.consciousness import her_model_state as hms

pytestmark = pytest.mark.unit

WIDTH = 16


def _pushed(rng, k: int) -> np.ndarray:
    return rng.standard_normal((k, WIDTH)).astype(np.float32)


def test_the_state_is_kept_where_the_prompt_was_read_and_where_it_stopped_less_every_push() -> None:
    rng = np.random.default_rng(7)
    pushed = _pushed(rng, 3)
    recorder = hms.StateRecorder(11, pushed)
    assert recorder.taken_out == 3
    prompt = rng.standard_normal((1, 9, WIDTH)).astype(np.float32)
    written = [rng.standard_normal((1, 1, WIDTH)).astype(np.float32) for _ in range(4)]
    recorder.begin(True)
    recorder.take(prompt)
    for h in written:
        recorder.take(h)
    state = recorder.ended()
    assert state is not None and state["layer"] == 11 and state["width"] == WIDTH and state["passes"] == 5
    both = hms.states_of(state)
    # Nothing pushed along is left in either.
    assert np.abs(both @ pushed.T).max() < 1e-2
    # What is left is the rest of what her model computed, at the prompt's last token and at the last pass.
    basis = np.linalg.qr(pushed.T)[0]
    for kept, h in ((both[0], prompt[0, -1]), (both[1], written[-1][0, -1])):
        assert np.allclose(kept, h - basis @ (basis.T @ h), atol=1e-2)


def test_nothing_is_read_for_a_generation_that_did_not_ask() -> None:
    recorder = hms.StateRecorder(3, np.zeros((0, 0), np.float32))
    recorder.begin(False)
    recorder.take(np.ones((1, 1, WIDTH), np.float32))
    assert recorder.ended() is None


def test_where_a_pass_of_many_tokens_came_after_writing_began_the_prompts_end_is_unknown() -> None:
    """A speculative draft is checked in one pass of several tokens: the pass before the first of one token need not be
    where the prompt ended."""
    recorder = hms.StateRecorder(3, np.zeros((0, 0), np.float32))
    recorder.begin(True)
    for length in (5, 1, 4, 1):
        recorder.take(np.ones((1, length, WIDTH), np.float32))
    state = recorder.ended()
    assert state is not None and state["prompt_end"] is None and state["written_end"]
    assert np.isnan(hms.states_of(state)[0]).all()


class _Hook:
    def __init__(self, layer: int) -> None:
        self._layer_idx, self.unsteered_tap = layer, None


class _Vector:
    def __init__(self, v: np.ndarray) -> None:
        self.v = v


class _Library:
    def __init__(self, by_layer: dict[int, dict[str, _Vector]]) -> None:
        self.by_layer, self.vectors = by_layer, {}

    def get_vectors_for_layer(self, layer: int) -> dict[str, _Vector]:
        return dict(self.by_layer.get(layer, {}))


class _Engine:
    def __init__(self, layers: list[int], rng) -> None:
        self._hooks = [_Hook(layer) for layer in layers]
        self._library = _Library({layer: {"a": _Vector(_pushed(rng, 1)[0]), "b": _Vector(_pushed(rng, 1)[0])}
                                  for layer in layers})


def test_it_reads_the_middle_steered_layer_free_to_read_less_what_every_layer_below_it_pushes(monkeypatch) -> None:
    monkeypatch.setattr(hms, "_RECORDER", None)
    engine = _Engine([3, 7, 11, 15, 19], np.random.default_rng(3))
    engine._hooks[0].unsteered_tap = print  # the latent bridge's, at the first steered layer
    recorder = hms.attach(engine, list(range(24)))
    assert recorder is not None and recorder.layer_idx == 15
    # Three layers below it, two directions each.
    assert recorder.taken_out == 6
    assert engine._hooks[3].unsteered_tap == recorder.take
    hms.begun({"record_her_state": True})
    engine._hooks[3].unsteered_tap(np.ones((1, 1, WIDTH), np.float32))
    assert hms.ended()["written_end"]
    hms.begun({})
    engine._hooks[3].unsteered_tap(np.ones((1, 1, WIDTH), np.float32))
    assert hms.ended() is None


def test_the_state_comes_back_to_whoever_asked_for_it_and_to_nobody_else() -> None:
    state = {"layer": 1, "width": 2, "taken_out": 0, "passes": 1, "prompt_end": None,
             "written_end": np.ones(2, np.float16).tobytes()}
    assert not hms.asked_for()
    hms.heard({"her_state": state})
    with hms.her_state_asked_for() as box:
        assert hms.asked_for()

        async def a_task_the_asking_spawned() -> None:
            hms.heard({"her_state": state})

        asyncio.run(a_task_the_asking_spawned())
    assert box["state"]["written_end"] == state["written_end"]
    assert not hms.asked_for()


def test_what_is_kept_is_read_back_with_what_came_of_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(hms, "_where", lambda: tmp_path)
    rng = np.random.default_rng(1)
    states = []
    for good in (True, False, True):
        values = rng.standard_normal(WIDTH).astype(np.float16)
        state = {"layer": 5, "width": WIDTH, "taken_out": 2, "passes": 9, "prompt_end": None,
                 "written_end": values.tobytes()}
        states.append(values)
        assert asyncio.run(hms.kept("a mend", state, good, failing_before=3))
    assert not asyncio.run(hms.kept("a mend", None, True))
    x, y, rows = hms.kept_so_far("a mend", root=tmp_path)
    assert x.shape == (3, 2, WIDTH) and list(y) == [True, False, True]
    assert np.allclose(x[:, 1], np.stack(states).astype(np.float32)) and np.isnan(x[:, 0]).all()
    assert rows[0]["failing_before"] == 3 and rows[0]["layer"] == 5
    assert hms.kept_so_far("something else", root=tmp_path)[0].shape[0] == 0


def test_where_nothing_is_read_for_a_generation_that_asked_it_says_why(caplog, monkeypatch) -> None:
    """LIVE 29 November 2026 two mends after the deploy left no record, and nothing said where the state was lost."""
    import logging

    from core.runtime import observation_pass

    recorder = hms.StateRecorder(35, np.zeros((0, 0), np.float32))
    monkeypatch.setattr(hms, "_RECORDER", recorder)
    with caplog.at_level(logging.INFO, logger="Aura.HerModelState"):
        hms.begun({"record_her_state": True})
        assert hms.ended() is None
        hms.begun({"record_her_state": True})
        with observation_pass.observation_pass():
            recorder.take(np.ones((1, 1, WIDTH), np.float32))
        assert hms.ended() is None
        assert not asyncio.run(hms.kept("a mend", None, True))
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "its layer's tap was never called" in said
    assert "each in an observation pass" in said
    assert "none came back with what she wrote" in said


def test_where_the_worker_says_how_long_the_prompt_is_drafted_passes_do_not_hide_its_end() -> None:
    """LIVE 29 November 2026 every mend's record had the prompt's end unknown: what she writes for code is checked
    several tokens a pass, so no pass of one token ever marked writing begun."""
    rng = np.random.default_rng(3)
    recorder = hms.StateRecorder(35, np.zeros((0, 0), np.float32))
    recorder.begin(True)
    recorder.prompt_of(9)
    chunks = [rng.standard_normal((1, n, WIDTH)).astype(np.float32) for n in (5, 4, 3, 3, 2)]
    for h in chunks:
        recorder.take(h)
    state = recorder.ended()
    both = hms.states_of(state)
    assert np.allclose(both[0], chunks[1][0, -1], atol=1e-2) and np.allclose(both[1], chunks[-1][0, -1], atol=1e-2)
    # A second attempt reads the prompt again: its end is the second's.
    recorder.begin(True)
    recorder.prompt_of(9)
    recorder.take(chunks[0])
    recorder.prompt_of(4)
    recorder.take(chunks[1])
    recorder.take(chunks[2])
    assert np.allclose(hms.states_of(recorder.ended())[0], chunks[1][0, -1], atol=1e-2)
    # Passes that do not meet the count leave it unknown rather than guessed.
    recorder.begin(True)
    recorder.prompt_of(8)
    for h in chunks[:3]:
        recorder.take(h)
    assert np.isnan(hms.states_of(recorder.ended())[0]).all()
