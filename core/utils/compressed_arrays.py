"""Arrays kept as one file that ``np.load`` reads back, compressed at zlib's fastest level.

``np.savez_compressed`` compresses at zlib's default level. MEASURED 3 December 2026 on two stores of her practice,
of 44,622 and of 100,000 positions, the fastest level took 0.053 and 0.039 seconds where the default took 0.157 and
0.166, for files 34 and 31 per cent larger, and both read back the same arrays. A store saved after every round of
practice pays that time every round, and more as it grows.

What is packed once and kept can take longer over it. MEASURED 12 December 2026 on 50,000 of her positions with what
two judges said of them: 16.8 bytes a position at zlib's fastest level, 13.5 at its sixth, and 9.4 packed by LZMA, in
0.8 seconds.
"""
from __future__ import annotations

import io
import zipfile
from collections.abc import Collection

import numpy as np

__all__ = ["arrays_as_bytes"]

#: zlib's fastest level.
LEVEL = 1


def arrays_as_bytes(*, once: bool = False, packed_already: Collection[str] = (), **arrays: np.ndarray) -> bytes:
    """``arrays`` as the bytes of one file ``np.load`` reads, each under its name, none of them pickled; the same arrays
    give the same bytes. What is packed ``once`` and not again with each save is packed as small as the file's form
    allows. Those named in ``packed_already`` are packed files themselves, and are kept as they are."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as kept:
        for name, array in arrays.items():
            one = io.BytesIO()
            np.lib.format.write_array(one, np.asanyarray(array), allow_pickle=False)
            # An entry names no time it was written, or the same arrays would never be the same file twice.
            packing = (zipfile.ZIP_STORED if name in packed_already else
                       zipfile.ZIP_LZMA if once else zipfile.ZIP_DEFLATED)
            kept.writestr(zipfile.ZipInfo(name + ".npy"), one.getbuffer(), compress_type=packing,
                          compresslevel=LEVEL if packing == zipfile.ZIP_DEFLATED else None)
    return out.getvalue()
