"""Bytes kept smaller and given back exactly as they were.

Every packing the standard library has is tried on what is given, and the smallest result is kept, with the packing's
name in front so it can be read back. Nothing is lost: what comes back is the same bytes, so whatever reads them is
none the wiser. Measured on her own records on 6 December 2026, how the pieces of a board move came to a twelfth of
its size and her history of turns to a quarter; looks she had already packed came to nine tenths, and so the packing
that wins differs from one thing to the next, which is why each is tried.

Bytes that do not begin with the mark are given back as they are: what was kept before this existed reads unchanged.
"""
from __future__ import annotations

import bz2
import lzma
import zlib
from collections.abc import Callable

__all__ = ["as_it_was", "smaller"]

_MARK = b"\x00Aura kept smaller v1\n"


def _lzma_packed(data: bytes) -> bytes:
    """``data`` by LZMA at its most thorough, looking back over no more than there is of it. At that setting it looks
    back 64 MB, and makes room to whatever it is given: MEASURED 12 December 2026, 673 MB for a record of 3 KB, and 1
    MB told how long the record is, for the same bytes."""
    longest = max(_LOOKS_BACK_AT_LEAST, min(len(data), _LOOKS_BACK_AT_MOST))
    return lzma.compress(data, format=lzma.FORMAT_XZ, filters=[
        {"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": longest}])


#: The least LZMA can look back over, by its own format, and what its most thorough setting looks back over.
_LOOKS_BACK_AT_LEAST, _LOOKS_BACK_AT_MOST = 4096, 64 * 2 ** 20

_PACKINGS: dict[bytes, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]] = {
    b"z": (lambda data: zlib.compress(data, 9), zlib.decompress),
    b"x": (_lzma_packed, lzma.decompress),
    b"b": (lambda data: bz2.compress(data, 9), bz2.decompress),
    b"-": (bytes, bytes),
}


#: How much of what is given the packings are tried on before the one that did best packs it all: as much as a deflate
#: window looks back over. Her largest side files are already packed by whoever wrote them, and trying every packing
#: on all 2.5 MB of one took half a second to save a twenty-fifth of it.
_TRIED_ON = 1 << zlib.MAX_WBITS


def _smallest(data: bytes) -> tuple[bytes, bytes]:
    return min(((tag, pack(data)) for tag, (pack, _unpack) in _PACKINGS.items()), key=lambda tried: len(tried[1]))


def smaller(data: bytes) -> bytes:
    """``data`` packed as small as the packings here make it, marked so ``as_it_was`` can give it back. Where it is
    longer than the packings are tried on, the one that did best on its beginning packs it all, and where that leaves
    it no smaller it is kept as it is."""
    data = bytes(data)
    if len(data) <= _TRIED_ON:
        tag, packed = _smallest(data)
    else:
        tag = _smallest(data[:_TRIED_ON])[0]
        packed = _PACKINGS[tag][0](data)
        if len(packed) >= len(data):
            tag, packed = b"-", data
    return _MARK + tag + packed


def as_it_was(kept: bytes) -> bytes:
    """The bytes ``smaller`` was given; bytes it never packed come back unchanged. Raises ValueError where the packed
    bytes do not unpack, so a damaged file is never read as if it were what was kept."""
    if not kept.startswith(_MARK):
        return bytes(kept)
    tag, packed = kept[len(_MARK):len(_MARK) + 1], kept[len(_MARK) + 1:]
    if tag not in _PACKINGS:
        raise ValueError(f"kept with a packing not known here: {tag!r}")
    try:
        return _PACKINGS[tag][1](packed)
    except (zlib.error, lzma.LZMAError, OSError, EOFError) as why:
        raise ValueError(f"what was kept does not unpack: {why}") from why
