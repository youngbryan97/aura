"""The quick judgement is fitted in a process of its own (core/cognition/a_quick_judgement_from_slow_ones.py).

LIVE 4 December 2026, 15:08, between games: fitted on a thread of her runtime, the layer held a core, and her event loop
waited 12.4 seconds on 3% of a core ("Ran meanwhile: Aura_Cognition_5 92% of a core at
a_quick_judgement_from_slow_ones.py:61 _dense").

Measured the same day on 74,454 positions of 60 parts over 3,000 inputs, one thread of numerics: fitted here, the calling
thread spent 1.20 s of CPU; fitted by the child, 0.13 s, packing what it sends. Both learned the same layer (held back
0.00290 to 0.00201, width 16).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from core.cognition import a_quick_judgement_from_slow_ones as quick


def _problem(n: int, per: int = 20, inputs: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    parts = np.sort(rng.integers(0, inputs - 1, size=(n, per)), axis=1).astype(np.int64)
    glance = rng.normal(0, 150, n)
    together = ((parts[:, 0] % 5) == (parts[:, 1] % 5)) * 90.0 + ((parts[:, 2] % 3) == (parts[:, 3] % 3)) * 60.0
    slow = glance + together + rng.normal(0, 10, n)
    return parts, glance, slow, rng.integers(0, 300, n), inputs


def test_the_child_learns_what_fitting_here_learns():
    parts, glance, slow, game, inputs = _problem(6_000)
    here = quick._learned_here(parts, glance, slow, game, inputs=inputs, scale=200.0, widths=(8, 16))
    there = quick.learned_from_slow_ones(parts, glance, slow, game, inputs=inputs, scale=200.0, widths=(8, 16))
    assert here is not None and there is not None
    assert there.first.shape == here.first.shape
    assert np.allclose(there.first, here.first, atol=1e-4)
    assert there.held_out_before == pytest.approx(here.held_out_before)
    assert there.held_out_after == pytest.approx(here.held_out_after, rel=1e-4)


def test_things_given_some_at_a_time_teach_what_they_teach_together(monkeypatch):
    parts, glance, slow, game, inputs = _problem(6_000)
    whole = quick.learned_from_slow_ones(parts, glance, slow, game, inputs=inputs, scale=200.0, widths=(8, 16))
    ends, given = [0, 1_000, 1_001, 4_000, 6_000], []

    def blocks():
        for start, end in zip(ends, ends[1:], strict=False):
            given.append(end - start)
            # Each block is as wide as its own widest thing: here one column of nothing more for each before it.
            padded = np.pad(parts[start:end], ((0, 0), (0, len(given) % 3)), constant_values=-1)
            yield padded, glance[start:end], slow[start:end], game[start:end]

    apart = quick.learned_a_block_at_a_time(blocks, inputs=inputs, scale=200.0, widths=(8, 16))
    assert given == [1_000, 1, 2_999, 2_000], "each block is read once, and in turn"
    assert whole is not None and apart is not None and apart.held_out_after == pytest.approx(whole.held_out_after, rel=1e-4)
    assert np.allclose(apart.first, whole.first, atol=1e-4)
    # With no child to be had, offline, they are put together here.
    monkeypatch.setattr(quick, "_in_a_process_of_its_own", lambda _asked, _blocks: None)
    here = quick.learned_a_block_at_a_time(blocks, inputs=inputs, scale=200.0, widths=(8, 16))
    assert here is not None and np.allclose(here.first, whole.first, atol=1e-4)


def test_the_child_answers_and_the_thread_that_asked_does_not_do_the_fit(monkeypatch):
    parts, glance, slow, game, inputs = _problem(40_000, per=40, inputs=1_500)
    answered: list[bool] = []
    asking = quick._in_a_process_of_its_own

    def watched(asked, blocks):
        said = asking(asked, blocks)
        answered.append(said is not None)
        return said

    monkeypatch.setattr(quick, "_in_a_process_of_its_own", watched)
    # The whole process's time: the compiled fit is done by threads of its own.
    spent_here = time.process_time()
    quick._learned_here(parts, glance, slow, game, inputs=inputs, scale=200.0)
    spent_here = time.process_time() - spent_here
    spent_asking = time.process_time()
    quick.learned_from_slow_ones(parts, glance, slow, game, inputs=inputs, scale=200.0)
    spent_asking = time.process_time() - spent_asking
    assert answered == [True], "no child answered, so the fit ran on the thread that asked"
    assert spent_asking < spent_here / 2, (spent_asking, spent_here)


def test_offline_fit_can_run_here_when_no_child_is_available(monkeypatch):
    from core.runtime import subprocess_gateway

    recorded: list[str] = []

    class _Refuses:
        def spawn(self, *args, **kwargs):
            raise OSError("no process may be started here")

    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", lambda: _Refuses())
    monkeypatch.setattr("core.runtime.errors.record_degradation",
                        lambda subsystem, error, **kwargs: recorded.append(kwargs.get("action", "")))
    parts, glance, slow, game, inputs = _problem(6_000)
    learned = quick.learned_from_slow_ones(parts, glance, slow, game, inputs=inputs, scale=200.0, widths=(8, 16))
    here = quick._learned_here(parts, glance, slow, game, inputs=inputs, scale=200.0, widths=(8, 16))
    assert learned is not None and here is not None
    assert learned.held_out_after == pytest.approx(here.held_out_after)
    assert recorded and "isolated fit gave no result" in recorded[0]


def test_live_fit_failure_does_not_move_work_back_into_the_runtime(monkeypatch):
    from core.runtime import state_ownership

    monkeypatch.setattr(state_ownership, "runtime_profile", lambda: state_ownership.RuntimeProfile.LIVE)
    monkeypatch.setattr(quick, "_in_a_process_of_its_own", lambda _asked, _blocks: None)

    def unsafe_fallback(*args, **kwargs):
        pytest.fail("the live runtime tried the heavy fit in its own interpreter")

    monkeypatch.setattr(quick, "_learned_here", unsafe_fallback)
    parts, glance, slow, game, inputs = _problem(32)
    assert quick.learned_from_slow_ones(parts, glance, slow, game, inputs=inputs, scale=200.0) is None
