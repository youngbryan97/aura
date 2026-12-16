"""Her compiled fit may read each side's parts in a zone as well: the zone that side sees a thing from, given for each
thing. A part numbered below ``zoned`` then also goes through a row of its own for that zone, which starts at nothing
and is pulled back to it by ``zone_pull``, so that it comes to hold only what the zone adds to what the part says
anywhere. In a game with a royal piece, the zone may be where that side's royal piece stands.

What the fit reads is checked against a reading written out here in numpy, with and without each thing's image and a
second hidden layer, and its first step against the slope of the loss, weight by weight. Nothing here knows a game."""
from __future__ import annotations

import numpy as np
import pytest

engine = pytest.importorskip("aura_board_search")


def _takes_zones() -> bool:
    try:
        engine.a_layer_fitted(np.zeros((1, 1), np.int16), 1, np.zeros(1, np.float32), np.zeros(1, np.float32),
                              np.zeros(1, np.int32), np.zeros(1, np.int32), inputs=1, hidden=1, scale=1.0, unit=1.0,
                              batch=1, rate=0.0, pull=0.0, passes=0, patience=1, seed=0, zone_pull=0.0)
    except TypeError:
        return False
    return True


pytestmark = [pytest.mark.unit, pytest.mark.skipif(not hasattr(engine, "a_layer_fitted") or not _takes_zones(),
                                                   reason="a build of the compiled search from before zones")]

# Forty things of three parts: parts 0 to 9 are read in zones, 10 to 13 (a count, say) are not; three zones.
N, ZONED, UNZONED, HIDDEN, ZONES = 40, 10, 4, 3, 3
ZONED_AT = ZONED + UNZONED
INPUTS = ZONED_AT + ZONES * ZONED
SCALE = UNIT = 100.0


@pytest.fixture(scope="module")
def things():
    rng = np.random.default_rng(3)
    parts = np.stack([np.concatenate([rng.choice(ZONED, 2, replace=False), [ZONED + rng.integers(UNZONED)]])
                      for _ in range(N)]).astype(np.int16)
    parts[::7, 1] = -1
    rest = np.arange(ZONED, INPUTS)
    return {"parts": parts, "glance": rng.normal(0, 50, N).astype(np.float32),
            "target": rng.uniform(0.1, 0.9, N).astype(np.float32),
            "zones": rng.integers(0, ZONES, size=(N, 2)).astype(np.uint8),
            "across": np.concatenate([rng.permutation(ZONED), rest]).astype(np.int32),
            "image": np.concatenate([rng.permutation(ZONED), rest]).astype(np.int32),
            "zone_image": np.array([2, 1, 0], np.int32),
            "glance_of_image": rng.normal(0, 50, N).astype(np.float32)}


def _fit(t, *, passes: int, second: int, imaged: bool, rate: float = 1e-4, zone_pull: float = 0.0, **more):
    on = np.arange(2 * N if imaged else N, dtype=np.int32)
    seen = {"image": t["image"], "glance_of_image": t["glance_of_image"], "zone_image": t["zone_image"]} if imaged else {}
    asked = {"inputs": INPUTS, "hidden": HIDDEN, "scale": SCALE, "unit": UNIT, "batch": 10 * N, "rate": rate,
             "pull": 0.0, "passes": passes, "patience": 99, "seed": 11, "threads": 1, "second": second,
             "across": t["across"], "zones": t["zones"].reshape(-1), "zoned": ZONED, "zoned_at": ZONED_AT,
             "zone_pull": zone_pull, **seen, **more}
    return engine.a_layer_fitted(t["parts"], t["parts"].shape[1], t["glance"], t["target"], on, on, **asked)


def _loss(t, w: np.ndarray, second: int, imaged: bool) -> float:
    """The fit's loss as written out here: each side's units from its parts and its zone's rows, then the output."""
    h = HIDDEN
    rows, bias = w[:INPUTS * h].reshape(INPUTS, h), w[INPUTS * h:(INPUTS + 1) * h]
    at = (INPUTS + 1) * h
    if second:
        upper = w[at:at + 2 * h * second].reshape(2 * h, second)
        at += 2 * h * second
        upper_bias, out = w[at:at + second], w[at + second:at + 2 * second]
    else:
        out = w[at:at + 2 * h]
    missed = []
    for in_image in ([False, True] if imaged else [False]):
        for i in range(N):
            parts = [int(p) for p in t["parts"][i] if p >= 0]
            if in_image:
                parts = [int(t["image"][p]) for p in parts]
            units = []
            for side in range(2):
                seen = parts if side == 0 else [int(t["across"][p]) for p in parts]
                zone = int(t["zones"][i, side])
                zone = int(t["zone_image"][zone]) if in_image else zone
                seen = seen + [ZONED_AT + zone * ZONED + p for p in seen if p < ZONED]
                units.append(np.maximum(bias + rows[seen].sum(0), 0))
            both = np.concatenate(units)
            added = w[-1] + (np.maximum(both @ upper + upper_bias, 0) @ out if second else both @ out)
            glance = t["glance_of_image"][i] if in_image else t["glance"][i]
            missed.append(1 / (1 + np.exp(-(glance + added * UNIT) / SCALE)) - t["target"][i])
    return float(np.mean(np.square(missed)))


@pytest.mark.parametrize("second", [0, 2])
@pytest.mark.parametrize("imaged", [False, True])
def test_the_fit_reads_zones_as_they_are_written_out_and_steps_down_the_slope(things, second, imaged):
    _b, before, start, _came = _fit(things, passes=0, second=second, imaged=imaged)
    w0 = np.frombuffer(start, np.float32).astype(np.float64)
    assert before == pytest.approx(_loss(things, w0, second, imaged), rel=1e-6)
    # The zones' rows start at nothing; the rest do not.
    assert not w0[ZONED_AT * HIDDEN:INPUTS * HIDDEN].any() and w0[:ZONED_AT * HIDDEN].any()
    moved = np.frombuffer(_fit(things, passes=1, second=second, imaged=imaged)[2], np.float32).astype(np.float64) - w0
    checked = 0
    for k in range(len(w0)):
        up, down = w0.copy(), w0.copy()
        up[k] += 1e-4
        down[k] -= 1e-4
        slope = (_loss(things, up, second, imaged) - _loss(things, down, second, imaged)) / 2e-4
        if abs(slope) > 1e-9:
            checked += 1
            assert np.sign(moved[k]) == -np.sign(slope), k
    assert checked > len(w0) // 2


def test_the_zones_pull_holds_their_rows_and_only_theirs_near_nothing(things):
    loose = np.frombuffer(_fit(things, passes=40, second=0, imaged=False, rate=1e-2)[2], np.float32)
    held = np.frombuffer(_fit(things, passes=40, second=0, imaged=False, rate=1e-2, zone_pull=10.0)[2], np.float32)
    zoned = slice(ZONED_AT * HIDDEN, INPUTS * HIDDEN)
    assert np.abs(held[zoned]).mean() < np.abs(loose[zoned]).mean() / 10


def test_zones_not_one_for_each_side_of_each_thing_are_refused(things):
    with pytest.raises(ValueError):
        _fit({**things, "zones": things["zones"][:-1]}, passes=1, second=0, imaged=False)
    with pytest.raises(ValueError):
        _fit(things, passes=1, second=0, imaged=False, zoned_at=INPUTS - 1)
