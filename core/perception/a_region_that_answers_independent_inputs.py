"""Test press-level visual contrasts in disjoint prespecified cohorts.

Maximum-statistic permutations cover every measured channel and cell. Confirmation
uses the fixed discovered pattern without selecting a second region. P-values
depend on randomized exchangeable trials; they do not identify a player.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
from scipy.ndimage import binary_dilation, label

from core.verify import invariant


@dataclass(frozen=True)
class ResponsiveRegion:
    bounds: tuple[int, int, int, int]
    discovery_p: float
    confirmation_p: float
    effect: float
    status: str = "search_hint_only"
    reference: str = "screen_unreferenced"
    sampling_bounds: tuple[int, int, int, int] | None = None


def _channel_contrast(data: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = data[flags], data[~flags]
    difference = a.mean(axis=0) - b.mean(axis=0)
    variance = a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b)
    return difference**2 / (variance + .2**2), difference


def _exact_assignments(count: int, selected: int) -> Iterator[np.ndarray]:
    for indices in combinations(range(count), selected):
        flags = np.zeros(count, dtype=bool)
        flags[list(indices)] = True
        yield flags


def _randomization_orders(
    flags: np.ndarray, rng: np.random.Generator, permutations: int,
) -> tuple[Iterator[np.ndarray], int, int]:
    selected = int(flags.sum())
    size = comb(len(flags), selected)
    if size <= 1024:
        return _exact_assignments(len(flags), selected), 0, size
    # Include the observed assignment alongside the Monte Carlo sample.
    return (rng.permutation(flags) for _ in range(permutations)), 1, permutations + 1


def _camera_answers(camera: np.ndarray, flags: np.ndarray, rng: np.random.Generator, permutations: int) -> bool:
    difference = float(np.linalg.norm(camera[flags].mean(axis=0) - camera[~flags].mean(axis=0)))
    if difference <= 1.5:
        return False
    orders, exceed, denominator = _randomization_orders(flags, rng, permutations)
    for order in orders:
        exceed += np.linalg.norm(camera[order].mean(axis=0) - camera[~order].mean(axis=0)) >= difference * (1 - 1e-12)
    return exceed / denominator <= .01


def region_from_press_features(features: np.ndarray, counts: np.ndarray, camera: np.ndarray | None,
                               keys: tuple[str, ...], cohorts: tuple[str, ...], *,
                               first_key: str, second_key: str, tile: int = 12,
                               permutations: int = 499, seed: int = 41,
                               available: np.ndarray | None = None) -> ResponsiveRegion | None:
    """Input rows are distinct admitted presses, never frames from one press."""
    if (not isinstance(features, np.ndarray) or features.ndim != 4 or not 1 <= features.shape[-1] <= 6
            or not 20 <= len(features) <= 40 or min(features.shape[1:3]) < 2
            or features.shape[1] * features.shape[2] > 600 or first_key == second_key
            or type(tile) is not int or not 6 <= tile <= 32
            or type(permutations) is not int or not 199 <= permutations <= 999
            or type(seed) is not int or seed < 0
            or not isinstance(counts, np.ndarray) or counts.shape != features.shape[:-1]
            or camera is not None and (not isinstance(camera, np.ndarray) or camera.shape != (len(features), 2)
                                       or camera.dtype.kind not in "fiu" or not np.isfinite(camera).all())
            or type(keys) is not tuple or type(cohorts) is not tuple
            or len(keys) != len(features) or len(cohorts) != len(features)
            or counts.dtype.kind not in "iu"
            or features.dtype.kind not in "fiu"
            or not np.isfinite(features).all() or not np.isfinite(counts).all() or np.any(counts < 0)):
        return None
    if available is None:
        available = np.repeat((counts >= 3)[..., None], features.shape[-1], axis=-1)
    if (not isinstance(available, np.ndarray) or available.shape != features.shape
            or available.dtype != bool):
        return None
    flags = np.asarray([k == first_key for k in keys])
    if any(k not in {first_key, second_key} for k in keys) or any(c not in {"discovery", "confirmation"} for c in cohorts):
        return None
    split = np.asarray([c == "discovery" for c in cohorts])
    # Cohort membership is created before outcomes or action labels are inspected.
    fit, held = features[split], features[~split]
    fit_flags, held_flags = flags[split], flags[~split]
    if any(np.count_nonzero(f == value) < 5 for f in (fit_flags, held_flags) for value in (False, True)):
        return None
    rng = np.random.default_rng(seed)
    if camera is not None and _camera_answers(camera[split], fit_flags, rng, permutations):
        return None
    channels = np.all(available[split], axis=0)
    if not np.any(channels):
        return None
    fit = np.where(channels, fit, 0.)
    statistic, difference = _channel_contrast(fit, fit_flags)
    orders, correction, denominator = _randomization_orders(fit_flags, rng, permutations)
    exceed = np.full(statistic.shape, correction, np.int32)
    threshold = statistic * (1 - 1e-12)
    for order in orders:
        null, _ = _channel_contrast(fit, order)
        exceed += np.max(null[channels]) >= threshold
    probability = exceed / denominator
    selected_channels = channels & (probability <= .01) & (abs(difference) >= .6)
    eligible = np.any(selected_channels, axis=-1)
    if not np.any(eligible) or eligible.mean() > .2:
        return None
    effect = np.linalg.norm(np.where(selected_channels, difference, 0.), axis=-1)
    groups, size = label(binary_dilation(eligible, iterations=1))
    components = []
    for number in range(1, size + 1):
        support = eligible & (groups == number)
        if np.any(support):
            components.append((float(effect[support].sum()), support))
    components.sort(key=lambda entry: entry[0], reverse=True)
    if not components or len(components) > 1 and components[1][0] >= .4 * components[0][0]:
        return None
    support = components[0][1]
    # Confirmation's values cannot change the region or its direction.
    selected_channels &= support[..., None]
    if not np.all(available[~split][:, selected_channels]):
        return None
    pattern = np.where(selected_channels, difference, 0.)
    norm = float(np.linalg.norm(pattern))
    if norm <= 1e-6:
        return None
    pattern /= norm
    held_values = np.einsum("nhwc,hwc->n", held, pattern)
    contrast = float(held_values[held_flags].mean() - held_values[~held_flags].mean())
    orders, exceed, denominator = _randomization_orders(held_flags, rng, permutations)
    for order in orders:
        exceed += held_values[order].mean() - held_values[~order].mean() >= contrast - abs(contrast) * 1e-12
    confirm_p = exceed / denominator
    if (contrast <= 0 or confirm_p > .01
            or camera is not None and _camera_answers(camera[~split], held_flags, rng, permutations)):
        return None
    yy, xx = np.nonzero(support)
    bounds = (int(xx.min()) * tile, int(yy.min()) * tile,
              (int(xx.max()) + 1) * tile, (int(yy.max()) + 1) * tile)
    # The measured response need not be the body's centre. Matching windows
    # and encoded boundary pixels ask the sampler to inspect nearby material.
    sampling = (max(0, bounds[0] - tile), max(0, bounds[1] - tile),
                min(features.shape[2] * tile, bounds[2] + tile), min(features.shape[1] * tile, bounds[3] + tile))
    return ResponsiveRegion(bounds,
                            float(probability[selected_channels].max()), float(confirm_p), float(effect[support].max()),
                            reference="screen_unreferenced" if camera is None else "distributed_translation",
                            sampling_bounds=sampling)


@invariant("perception.pixel_response_uses_distinct_confirmation_cohorts", scope="perception",
           owner="core/perception/a_region_that_answers_independent_inputs.py", observational=False)
def _pixel_cohort_invariant() -> tuple:
    data = np.zeros((24, 4, 5, 3), np.float32)
    counts = np.full((24, 4, 5), 4)
    camera = np.zeros((24, 2))
    keys = ("a", "b") * 12
    cohorts = ("discovery",) * 12 + ("confirmation",) * 12
    assert region_from_press_features(data, counts, camera, keys, cohorts, first_key="a", second_key="b") is None
    return ()
