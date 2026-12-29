"""A closure reading fits the same core hundreds of times, so its part of the work is done once, and no number moves."""

from __future__ import annotations

import numpy as np
import pytest

from core.subject import closure
from core.subject.closure import _fit_nested, _Narrow, _scored, forward_folds
from core.subject.estimate import NarrowModel, fit_predict

pytestmark = pytest.mark.unit


def _world(rows: int = 260, own: int = 400, outside: int = 90, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A core wider than it is long, an outside that drifts beside it, and targets one outside column helps to move."""
    rng = np.random.default_rng(seed)
    slow = rng.normal(size=(rows, 12)).cumsum(axis=0)
    core = slow @ rng.normal(size=(12, own)) * 0.1 + rng.normal(size=(rows, own))
    beyond = slow @ rng.normal(size=(12, outside)) * 0.1 + rng.normal(size=(rows, outside))
    targets = core[:, :7] @ rng.normal(size=(7, 9)) * 0.3 + rng.normal(size=(rows, 9))
    targets[:, 4] += 2.0 * beyond[:, 11]
    return core, beyond, targets


@pytest.mark.parametrize("fold", [0, 1, 2])
@pytest.mark.parametrize("added", [0, 1, 90])
def test_the_shared_fit_is_the_whole_fit(fold: int, added: int) -> None:
    core, beyond, targets = _world(seed=fold)
    train, validate, test = forward_folds(core.shape[0])[fold]
    model = NarrowModel(core, targets, train=train, validate=validate)
    assert model.serves
    shared = model.fit(beyond[:, :added] if added else None, test=test)
    whole = fit_predict(
        np.hstack([core, beyond[:, :added]]) if added else core, targets,
        train=train, validate=validate, test=test, own_width=core.shape[1] if added else None,
    )
    assert shared.sse == pytest.approx(whole.sse, rel=1e-6)
    assert np.allclose(shared.row_sse, whole.row_sse, rtol=1e-5, atol=1e-8)
    for said in ("alpha", "base", "n_train", "n_test", "width_in", "width_out"):
        assert getattr(shared, said) == pytest.approx(getattr(whole, said)), said


@pytest.mark.parametrize("fold", [0, 1, 2])
def test_the_screened_fit_lets_in_the_same_columns(fold: int, monkeypatch: pytest.MonkeyPatch) -> None:
    core, beyond, targets = _world(seed=10 + fold)
    train, validate, test = forward_folds(core.shape[0])[fold]
    monkeypatch.setattr(closure, "_COLUMNS_AT_ONCE", 13)
    shared = _Narrow(core, targets).beside(beyond, train=train, validate=validate, test=test)
    whole = _fit_nested(np.hstack([core, beyond]), targets, train=train, validate=validate, test=test,
                        own_width=core.shape[1])
    assert shared.width_in == whole.width_in
    assert shared.width_in > core.shape[1], "the column that moves a target was not let in, so nothing was compared"
    assert shared.sse == pytest.approx(whole.sse, rel=1e-6)


def test_a_core_with_more_turns_than_columns_is_fitted_as_it_was() -> None:
    core, beyond, targets = _world(own=20)
    train, validate, test = forward_folds(core.shape[0])[2]
    assert not NarrowModel(core, targets, train=train, validate=validate).serves
    shared = _Narrow(core, targets).beside(beyond, train=train, validate=validate, test=test)
    whole = _fit_nested(np.hstack([core, beyond]), targets, train=train, validate=validate, test=test,
                        own_width=core.shape[1])
    assert shared == whole


def test_the_core_is_multiplied_out_once_a_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    core, beyond, targets = _world()
    made: list[int] = []
    real = NarrowModel.__init__

    def counted(self: NarrowModel, *args: object, **kwargs: object) -> None:
        made.append(1)
        real(self, *args, **kwargs)

    monkeypatch.setattr(NarrowModel, "__init__", counted)
    monkeypatch.setattr(closure, "fit_predict", lambda *a, **k: pytest.fail("a wide core was fitted from the start again"))
    _scored(core, np.zeros((core.shape[0], 0)), targets, beyond, seed=3, draws=12)
    assert len(made) == 3


def test_a_fit_is_not_scored_on_rows_it_was_fitted_on() -> None:
    core, _beyond, targets = _world()
    train, validate, _test = forward_folds(core.shape[0])[1]
    with pytest.raises(ValueError, match="never saw"):
        NarrowModel(core, targets, train=train, validate=validate).fit(None, test=validate)
