"""The one predictor everything is scored against.

Half the battery is a comparison of two fits: with a channel and without it,
with the internal state and without it, whole against cut. A comparison like
that is only worth anything when both sides get the same model class, the same
regularisation and the same held-out rows, because otherwise the winner is
whichever side was allowed more freedom.

So there is one estimator here and everything uses it. Ridge regression from a
standardised feature block to a standardised target block, with the ridge
strength chosen on a validation split rather than set by hand, scored as
normalised squared error on rows the fit never saw. A model that has learned
nothing scores 1.0, which is what predicting the training mean gets you, and
that ceiling is what makes a loss ratio readable.

The ridge strength is chosen per target column, not once for the block. One
alpha for forty targets is one compromise for forty different problems, and it
falls hardest on the model with the most inputs: a wide model that needs heavy
shrinkage on three of its targets and none on the rest gets neither. That
asymmetry is enough to make a cut model beat the intact one out of sample,
which reads as "cutting helps" and means the comparison was not fair. Ten
alphas, chosen column by column on the validation rows.

And when one model is a restriction of another — the cut model is the intact
one with the cross-block weights held at zero — the wider model gets a second
penalty of its own for the columns the narrower one does not have. Without it
a target that its own block already predicts almost perfectly is made worse by
every extra input, however well regularised, because one shared penalty cannot
shrink the additions without also shrinking what was working: deliberation's
change is predicted at a loss of 0.06 from deliberation alone and 0.17 once
thirty-six more columns are offered. With a separate penalty the wide model can
reproduce the narrow one exactly by sending that penalty to infinity, so a
negative result is no longer available to it and a positive one is information.

Two guards matter more than the arithmetic. A column that never moves is
dropped rather than standardised, because dividing by its spread invents
structure out of float noise. And the split is contiguous in time, never
shuffled: rows next to each other in a trajectory are nearly the same row, and
a shuffled split lets the model see the answer sitting beside the question.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Fit", "NarrowModel", "fit_predict", "held_out_loss", "split_rows"]

#: Ridge strengths tried. The top of this grid matters as much as the bottom.
#: A cut model is a restriction of the intact model — the same fit with the
#: cross-block weights held at zero — so the intact model should never lose to
#: it out of sample. It can anyway, if the grid does not reach far enough for
#: the wide model to shrink its extra inputs away, and then the irreducibility
#: score comes out negative, which reads as "cutting helps" and means "the wide
#: model was not allowed to regularise". Ten decades, so it is.
ALPHAS: tuple[float, ...] = (
    1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6,
)

_FLAT = 1e-9

#: The grid's third place, the penalty of each column, where a fit works from the rows' inner products and needs none.
_NO_VECTOR: np.ndarray = np.zeros(0)


@dataclass(frozen=True, slots=True)
class Fit:
    """What a fit cost on rows it never saw."""

    loss: float
    #: Median of the per-column ridge strengths chosen, for the record. The
    #: fit itself used one per target column.
    alpha: float
    n_train: int
    n_test: int
    width_in: int
    width_out: int
    degenerate: bool = False
    #: Raw test error and the error of predicting the training mean, kept so
    #: several fits over different target blocks can be added up exactly
    #: rather than averaged as ratios, which would weight a one-column block
    #: the same as a forty-column one.
    sse: float = 0.0
    base: float = 0.0
    #: The squared error of each test row, summed over the target columns, in
    #: row order: what a block bootstrap over the scored rows resamples.
    row_sse: tuple[float, ...] = ()

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "loss": round(self.loss, 6),
            "alpha": self.alpha,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "width_in": self.width_in,
            "width_out": self.width_out,
            "degenerate": self.degenerate,
        }


def split_rows(n: int, *, train: float = 0.6, validate: float = 0.2) -> tuple[slice, slice, slice]:
    """Contiguous train / validate / test, in time order."""
    a = int(n * train)
    b = int(n * (train + validate))
    return slice(0, a), slice(a, b), slice(b, n)


def _standardise(block: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and scale by the reference rows only, so test rows stay unseen."""
    centre = reference.mean(axis=0)
    spread = reference.std(axis=0)
    keep = spread > _FLAT
    if not keep.any():
        return np.zeros((block.shape[0], 0)), keep
    return (block[:, keep] - centre[keep]) / spread[keep], keep


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Ridge weights, where an infinite penalty means the column is switched off.

    Infinity is how the grid says "fit without these columns at all". Put
    through the arithmetic it makes the Gram matrix non-finite and the solve
    returns nothing usable, so those columns are dropped from the fit and their
    weights are returned as exact zeros — which is what an infinite penalty
    means and what the caller needs to fall back to the narrower model.
    """
    n_features = x.shape[1]
    penalty = np.full(n_features, float(alpha)) if np.isscalar(alpha) else np.asarray(alpha, dtype=np.float64)
    live = np.isfinite(penalty)
    if not live.all():
        weights = np.zeros((n_features, y.shape[1]) if y.ndim > 1 else (n_features,))
        if live.any():
            weights[live] = _ridge(x[:, live], y, penalty[live])
        return weights
    rows, columns = x.shape
    if rows < columns:
        # More columns than rows: the same weights from an n-by-n system,
        # w = D^-1 X^T (X D^-1 X^T + I)^-1 y, exact for every positive penalty.
        # The closure periphery is about eight thousand columns over two
        # thousand rows since its reader took in histories, and the p-by-p
        # Gram matrix cost (p/n)^3 times as much on every one of the thousands
        # of solves a closure reading makes.
        scaled = x / penalty
        kernel = scaled @ x.T + np.eye(rows)
        try:
            return scaled.T @ np.linalg.solve(kernel, y)
        except np.linalg.LinAlgError:
            return scaled.T @ (np.linalg.pinv(kernel) @ y)
    gram = x.T @ x + np.diag(penalty)
    try:
        return np.linalg.solve(gram, x.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(gram) @ (x.T @ y)


def _penalties(width: int, own_width: int | None) -> list[tuple[float, float, np.ndarray]]:
    """Every penalty vector to try, with the two strengths that made it.

    The nested grid is a path rather than a product: each own-strength is
    paired first with the addition switched off — which is the narrow model
    exactly — and then each own-strength is paired with the matching
    extra-strength. That is a hundred candidates reduced to twenty, and it keeps
    the end that matters: the narrow model is always reachable.

    It does not keep every degree of leaning on the addition, and the earlier
    version of this sentence said it did. Measured on the seed-7 recording of 25
    September, sweeping the full product instead moved the S,D->C interaction
    gain's lower bound from -0.08299 to -0.08223 and moved A,S->G's the wrong
    way, from +0.00361 to +0.00051, because the extra candidates cost more in
    fold-to-fold spread than they bought in mean. The diagonal is what the
    estimator uses and the product is not better here.

    Switched off means off. The pairing used to be the largest finite strength
    in the grid, which shrinks the addition toward zero and never to it, so the
    wide model could not actually fall back to the narrow one — and on a fold
    whose validation rows did not represent its test rows it lost to the model
    it contains. One fold in five of run_032 scored the whole core at -0.249
    that way against four folds agreeing near +0.03, which dragged the mean
    below zero and inflated the standard error enough to sink the criterion.
    A model offered more information cannot do worse than one offered less;
    that is a fact about nested hypothesis classes, and the grid was the only
    reason it did not hold here.
    """
    if own_width is None or own_width >= width:
        return [(alpha, alpha, np.full(width, alpha)) for alpha in ALPHAS]
    out: list[tuple[float, float, np.ndarray]] = []
    pairs = [(own, math.inf) for own in ALPHAS] + [
        (own, extra) for own, extra in zip(ALPHAS, ALPHAS, strict=True)
    ]
    for own, extra in pairs:
        vector = np.empty(width)
        vector[:own_width] = own
        vector[own_width:] = extra
        out.append((own, extra, vector))
    return out


def _within_one_standard_error(
    scores: np.ndarray, spread: np.ndarray, grid: list[tuple[float, float, np.ndarray]]
) -> np.ndarray:
    """The most-shrunk penalty that is not measurably worse than the best.

    The grid already contains the narrow model exactly, so a wide model can in
    principle fall back to it. It cannot do so reliably, because it is given
    twice as many candidates to choose between on the same validation rows: a
    finite addition that wins there by chance is taken, and loses on the test
    rows. That asymmetry runs one way, against the model offered more, and it
    is what run_031 read as a negative gain on both sides of every cut — each
    half predicted itself better than the whole system predicted it.

    A model is only preferred over a more heavily penalised one when it beats
    it by more than the validation rows can resolve. One standard error of the
    best candidate's own error is that resolution; the rule is Breiman's and
    the quantity is measured from the rows rather than chosen here.

    Ties go to the addition being switched off, then to the heavier own
    penalty, so the fallback is the narrow model rather than the first index.
    """
    width_out = scores.shape[1]
    shrinkage = np.array(
        [(math.inf if extra == math.inf else extra, own) for own, extra, _ in grid],
        dtype=float,
    )
    order = np.lexsort((-shrinkage[:, 1], -shrinkage[:, 0]))
    chosen = np.zeros(width_out, dtype=int)
    for column in range(width_out):
        best = int(np.argmin(scores[:, column]))
        bar = scores[best, column] + spread[best, column]
        for index in order:
            if scores[index, column] <= bar:
                chosen[column] = int(index)
                break
        else:
            chosen[column] = best
    return chosen


def fit_predict(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    train: slice,
    validate: slice,
    test: slice,
    own_width: int | None = None,
    penalty_grid: list[tuple[float, float, np.ndarray]] | None = None,
    paired_selection: bool = False,
    feature_limit: float | None = None,
) -> Fit:
    """Ridge from features to targets, alpha picked on validate, scored on test.

    The loss is squared error on the test rows divided by the error of
    predicting the training mean. 1.0 means the features carried nothing;
    below 1.0 is how much they carried.

    ``own_width`` marks how many leading columns belong to the narrower model
    this one is being compared against. Those get one penalty and the rest get
    another, both searched, so the wide model can shrink its additions away and
    reproduce the narrow model rather than being beaten by it.
    """
    if feature_limit is not None and (not math.isfinite(feature_limit) or feature_limit <= 0.0):
        raise ValueError("feature_limit must be finite and positive")
    reference = features[train]
    if reference.shape[0] < 4 or targets[train].shape[0] < 4:
        return Fit(1.0, 0.0, reference.shape[0], targets[test].shape[0], 0, targets.shape[1], True)

    x_all, keep_x = _standardise(features, reference)
    if feature_limit is not None:
        # Candidate-only bounded extrapolation, in training standard deviations.
        # Apply the same declared transform to all splits. Neither test labels
        # nor a test-derived scale may determine the limit.
        x_all = np.clip(x_all, -feature_limit, feature_limit)
    y_reference = targets[train]
    y_centre = y_reference.mean(axis=0)
    y_spread = y_reference.std(axis=0)
    keep_y = y_spread > _FLAT
    if not keep_y.any() or x_all.shape[1] == 0:
        return Fit(
            1.0,
            0.0,
            reference.shape[0],
            targets[test].shape[0],
            int(keep_x.sum()),
            int(keep_y.sum()),
            True,
        )
    y_all = (targets[:, keep_y] - y_centre[keep_y]) / y_spread[keep_y]

    x_train, y_train = x_all[train], y_all[train]
    x_validate, y_validate = x_all[validate], y_all[validate]
    x_test, y_test = x_all[test], y_all[test]

    width_out = y_all.shape[1]
    # `own_width` counts columns of the caller's block; standardising may have
    # dropped some, so it is remapped through the same mask.
    kept_own = int(keep_x[:own_width].sum()) if own_width is not None else None
    # Prospective estimators may supply a declared grid. The default remains
    # the preregistered path; remap an explicit grid through the same mask.
    grid = (
        [(own, extra, vector[keep_x]) for own, extra, vector in penalty_grid]
        if penalty_grid is not None else _penalties(x_all.shape[1], kept_own)
    )
    if not grid or any(vector.shape != (x_all.shape[1],) for _, _, vector in grid):
        raise ValueError("each penalty vector must match the feature width")
    scores = np.full((len(grid), width_out), np.inf)
    spread = np.zeros((len(grid), width_out))
    rows = int(x_validate.shape[0])
    validation_errors = []
    for index, (_own, _extra, penalty) in enumerate(grid):
        weights = _ridge(x_train, y_train, penalty)
        if x_validate.size:
            errors = (x_validate @ weights - y_validate) ** 2
            if paired_selection:
                validation_errors.append(errors)
            scores[index] = errors.mean(axis=0)
            if rows > 1:
                spread[index] = errors.std(axis=0, ddof=1) / math.sqrt(rows)
    if paired_selection and validation_errors and rows > 1:
        # Candidate-only option: models err on the same validation rows.
        # Compare their paired loss differences, rather than using the much
        # larger spread of one model's absolute error as the comparison's SE.
        errors = np.asarray(validation_errors)
        best = np.argmin(scores, axis=0)
        reference_errors = errors[best, :, np.arange(width_out)].T
        spread = (errors - reference_errors[None, :, :]).std(axis=1, ddof=1) / math.sqrt(rows)
        shrinkage = np.asarray([(extra, own) for own, extra, _ in grid])
        order = np.lexsort((-shrinkage[:, 1], -shrinkage[:, 0]))
        chosen = np.asarray([
            next(i for i in order if scores[i, c] - scores[best[c], c] <= spread[i, c] + 1e-15)
            for c in range(width_out)
        ])
    else:
        chosen = (
            _within_one_standard_error(scores, spread, grid)
            if x_validate.size
            else np.zeros(width_out, dtype=int)
        )

    # Refit on train + validate once the alphas are chosen: the validation rows
    # are data, and holding them out of the final fit throws away a fifth of
    # the trajectory for no benefit once they have done their job.
    x_full = np.vstack([x_train, x_validate])
    y_full = np.vstack([y_train, y_validate])
    predicted = np.zeros_like(y_test)
    for index, (_own, _extra, penalty) in enumerate(grid):
        columns = np.flatnonzero(chosen == index)
        if columns.size == 0:
            continue
        weights = _ridge(x_full, y_full[:, columns], penalty)
        if x_test.size:
            predicted[:, columns] = x_test @ weights

    residual = float(np.sum((predicted - y_test) ** 2)) if x_test.size else 0.0
    baseline = float(np.sum(y_test**2)) if y_test.size else 0.0
    loss = residual / baseline if baseline > _FLAT else 1.0
    best_alpha = float(np.median([grid[i][0] for i in chosen])) if width_out else 0.0
    return Fit(
        loss=float(loss),
        alpha=best_alpha,
        n_train=int(x_full.shape[0]),
        n_test=int(x_test.shape[0]),
        width_in=int(x_all.shape[1]),
        width_out=int(y_all.shape[1]),
        sse=residual,
        base=baseline,
        row_sse=tuple(float(v) for v in ((predicted - y_test) ** 2).sum(axis=1)) if x_test.size else (),
    )


def held_out_loss(features: np.ndarray, targets: np.ndarray) -> Fit:
    """The common case: one trajectory, split in time, scored once."""
    train, validate, test = split_rows(features.shape[0])
    return fit_predict(features, targets, train=train, validate=validate, test=test)


class NarrowModel:
    """The narrower model of a comparison under one split, worked out once for every wider model set beside it.

    A closure reading fits the same core several hundred times, each time beside
    another copy of the outside. The core is tens of thousands of columns now
    that its organs are read whole, over a few thousand turns, and each of those
    fits multiplied it out again for all thirty of its penalties: measured on 29
    December, a reading at the width a campaign ends with had not finished its
    first fold after nine minutes on four cores.

    Ridge needs only the inner products between rows when there are more columns
    than rows (`_ridge`'s dual), and a block under one penalty enters those as
    one matrix divided by that penalty. So the core's matrix is made once per
    split, the added columns make a small one of their own, and a fit is a solve
    in the number of turns. The numbers are `fit_predict`'s, penalties, choice,
    refit and scoring alike.

    `serves` says whether a split has more core columns than fitted rows. Where
    it hasn't, nothing is saved and `fit_predict` is the one to call.
    """

    def __init__(self, own: np.ndarray, targets: np.ndarray, *, train: slice, validate: slice) -> None:
        self.train, self.validate = train, validate
        fitted = validate.stop - train.start
        self.serves = bool(
            train.start == 0 and validate.start == train.stop and validate.stop > validate.start
            and train.stop >= 4 and own.shape[1] > fitted
        )
        self.width = 0
        if not self.serves:
            return
        block, _keep = _standardise(own, own[train])
        self.width = int(block.shape[1])
        if self.width <= fitted:
            self.serves = False
            return
        self._gram = block @ block.T
        reference = targets[train]
        spread = reference.std(axis=0)
        keep = spread > _FLAT
        if not keep.any():
            self.serves = False
            return
        self._targets = (targets[:, keep] - reference.mean(axis=0)[keep]) / spread[keep]
        self._raw = reference
        self._validated: dict[float, np.ndarray] = {}
        self._refitted: dict[float, np.ndarray] = {}
        self._left: tuple[float, np.ndarray] | None = None

    def _predicted(self, gram: np.ndarray, fitted: slice, scored: slice, columns: Any = slice(None)) -> np.ndarray:
        """What ridge fitted on `fitted` says of `scored`, from the penalised inner products of the rows."""
        kernel = gram[fitted, fitted] + np.eye(fitted.stop - fitted.start)
        wanted = self._targets[fitted][:, columns]
        try:
            weights = np.linalg.solve(kernel, wanted)
        except np.linalg.LinAlgError:
            weights = np.linalg.pinv(kernel) @ wanted
        return gram[scored, fitted] @ weights

    def _chosen(self, beside: np.ndarray | None) -> tuple[list[tuple[float, float]], np.ndarray]:
        """The penalties tried and, for each target, the one its validation rows pick."""
        grid = [(alpha, math.inf) for alpha in ALPHAS]
        if beside is None:
            grid = [(alpha, alpha) for alpha in ALPHAS]
        else:
            grid += [(alpha, alpha) for alpha in ALPHAS]
        wanted = self._targets[self.validate]
        scores = np.empty((len(grid), wanted.shape[1]))
        spread = np.zeros_like(scores)
        for index, (own, other) in enumerate(grid):
            if beside is not None and other != math.inf:
                said = self._predicted((self._gram + beside) / own, self.train, self.validate)
            else:
                if own not in self._validated:
                    self._validated[own] = self._predicted(self._gram / own, self.train, self.validate)
                said = self._validated[own]
            errors = (said - wanted) ** 2
            scores[index] = errors.mean(axis=0)
            if wanted.shape[0] > 1:
                spread[index] = errors.std(axis=0, ddof=1) / math.sqrt(wanted.shape[0])
        return grid, _within_one_standard_error(scores, spread, [(own, other, _NO_VECTOR) for own, other in grid])

    def alpha(self) -> float:
        """The narrow model's own penalty, as its `fit_predict` reports it."""
        grid, chosen = self._chosen(None)
        return float(np.median([grid[i][0] for i in chosen]))

    def left_unexplained(self, alpha: float) -> np.ndarray:
        """What the narrow model at `alpha` leaves of each target on the training rows, at unit spread."""
        if self._left is not None and self._left[0] == alpha:
            return self._left[1]
        rows = self.train
        spread = self._raw.std(axis=0)
        wanted = (self._raw - self._raw.mean(axis=0)) / np.where(spread > 1e-12, spread, 1.0)
        kernel = self._gram[rows, rows] / alpha
        try:
            left = wanted - kernel @ np.linalg.solve(kernel + np.eye(rows.stop), wanted)
        except np.linalg.LinAlgError:
            left = wanted - kernel @ (np.linalg.pinv(kernel + np.eye(rows.stop)) @ wanted)
        size = left.std(axis=0)
        left = left / np.where(size > 1e-12, size, 1.0)
        self._left = (alpha, left - left.mean(axis=0))
        return self._left[1]

    def fit(self, added: np.ndarray | None, *, test: slice) -> Fit:
        """`fit_predict` of the core with `added` beside it, or of the core alone, scored on rows after the fitted."""
        extra, beside = 0, None
        if added is not None and added.shape[1]:
            block, _keep = _standardise(added, added[self.train])
            extra = int(block.shape[1])
            beside = block @ block.T if extra else None
        grid, chosen = self._chosen(beside)
        whole, after = slice(0, self.validate.stop), slice(self.validate.stop, self._targets.shape[0])
        if test.start < after.start:
            raise ValueError("a fit is scored on rows it never saw")
        scored = slice(test.start - after.start, test.stop - after.start)
        wanted = self._targets[test]
        said = np.zeros_like(wanted)
        for index, (own, other) in enumerate(grid):
            columns = np.flatnonzero(chosen == index)
            if columns.size == 0:
                continue
            if beside is not None and other != math.inf:
                said[:, columns] = self._predicted((self._gram + beside) / own, whole, test, columns)
                continue
            if own not in self._refitted:
                self._refitted[own] = self._predicted(self._gram / own, whole, after)
            said[:, columns] = self._refitted[own][scored][:, columns]
        missed = (said - wanted) ** 2
        residual, baseline = float(np.sum(missed)), float(np.sum(wanted**2))
        return Fit(
            loss=float(residual / baseline if baseline > _FLAT else 1.0),
            alpha=float(np.median([grid[i][0] for i in chosen])),
            n_train=int(whole.stop),
            n_test=int(wanted.shape[0]),
            width_in=self.width + extra,
            width_out=int(wanted.shape[1]),
            sse=residual,
            base=baseline,
            row_sse=tuple(float(v) for v in missed.sum(axis=1)),
        )
