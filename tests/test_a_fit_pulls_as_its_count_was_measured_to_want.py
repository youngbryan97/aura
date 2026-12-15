"""A quick judgement's fit pulls toward nothing as hard as fits of its size were measured to want
(core/cognition/a_quick_judgement_from_slow_ones.PULLS_MEASURED)."""
from __future__ import annotations

import numpy as np
import pytest

from core.cognition import a_quick_judgement_from_slow_ones as quick


def test_the_measured_counts_get_the_pull_measured_best_and_the_nearest_outside_them() -> None:
    (few, most), (many, least) = quick.PULLS_MEASURED
    assert quick.pull_for(few) == most
    assert quick.pull_for(many) == least
    assert quick.pull_for(few // 5) == most
    assert quick.pull_for(many * 4) == least


def test_between_them_the_pull_falls_steadily_on_a_log_scale() -> None:
    (few, most), (many, least) = quick.PULLS_MEASURED
    counts = np.geomspace(few, many, 9).astype(int)
    pulls = [quick.pull_for(int(n)) for n in counts]
    assert all(a >= b for a, b in zip(pulls, pulls[1:], strict=False))
    middle = int(np.sqrt(few * many))
    assert quick.pull_for(middle) == pytest.approx(np.sqrt(most * least), rel=1e-3)


def test_the_fit_is_given_the_pull_for_how_many_things_it_has(monkeypatch) -> None:
    given = []
    real = quick._fit

    def fit(*args, **kwargs):
        given.append(args[10] if len(args) > 10 else kwargs.get("pull"))
        return real(*args, **kwargs)

    monkeypatch.setattr(quick, "_compiled_fit", lambda: None)
    monkeypatch.setattr(quick, "_fit", fit)
    rng = np.random.default_rng(3)
    n, inputs = 400, 12
    parts = rng.integers(0, inputs, (n, 3)).astype(np.int16)
    slow = (parts.astype(np.float32) - inputs / 2).sum(1) * 40.0
    quick._learned_here(parts, np.zeros(n, np.float32), slow, np.arange(n) // 4, inputs=inputs, scale=200.0,
                        widths=(4,))
    assert given == [quick.pull_for(n)]
