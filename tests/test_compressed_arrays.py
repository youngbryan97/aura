"""Arrays kept quickly read back through ``np.load`` as they were, and nothing is pickled."""
from __future__ import annotations

import io

import numpy as np
import pytest

from core.utils.compressed_arrays import arrays_as_bytes

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("how", [{}, {"once": True}, {"packed_already": ("parts", "empty")}],
                         ids=["quickly", "once", "packed already"])
def test_every_array_reads_back_as_it_was(how):
    rng = np.random.default_rng(3)
    arrays = {"parts": rng.integers(-1, 900, size=(500, 32)).astype(np.int16), "slow": rng.standard_normal(500)
              .astype(np.float32), "game": np.arange(500, dtype=np.int64), "squares": np.array(64),
              "kinds": np.array(["a", "bb", "c"]), "learning": np.array('{"asked": 3}'), "empty": np.zeros((0, 4))}
    held = np.load(io.BytesIO(arrays_as_bytes(**how, **arrays)), allow_pickle=False)
    assert sorted(held.files) == sorted(arrays)
    for name, array in arrays.items():
        assert held[name].dtype == array.dtype and held[name].shape == array.shape
        assert np.array_equal(held[name], array)


def test_an_array_of_objects_is_refused():
    with pytest.raises(ValueError):
        arrays_as_bytes(things=np.array([{"a": 1}], dtype=object))


def test_the_same_arrays_are_the_same_file_whenever_they_are_kept(monkeypatch):
    """A store unchanged since it was last kept need not be written again, which its bytes have to show."""
    import time

    arrays = {"parts": np.arange(4000).reshape(-1, 8), "scale": np.array(180.5)}
    for how in ({}, {"once": True}, {"packed_already": ("parts",)}):
        first = arrays_as_bytes(**how, **arrays)
        with monkeypatch.context() as later:
            later.setattr(time, "localtime", lambda *_a: time.struct_time((2031, 5, 6, 7, 8, 9, 0, 1, 0)))
            assert arrays_as_bytes(**how, **arrays) == first
    assert len(arrays_as_bytes(once=True, **arrays)) < len(arrays_as_bytes(**arrays))
    assert len(arrays_as_bytes(packed_already=("parts",), **arrays)) > arrays["parts"].nbytes
