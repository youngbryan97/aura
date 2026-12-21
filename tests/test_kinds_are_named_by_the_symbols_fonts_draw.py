"""Kinds drawn alike are named as the set of symbols Unicode names that they are drawn like, member by member.

No test here needs a font on the machine: a font's character map is built byte by byte, and two made-up fonts draw
shapes for the symbols they hold.
"""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from core.perception import kinds_named_by_drawn_symbols as named
from core.perception.kinds_named_by_drawn_symbols import (
    DrawnSymbols,
    codes_each_face_draws,
    drawing_of,
    named_kinds,
)

SIZE = 96


def _canvas() -> tuple[np.ndarray, np.ndarray]:
    return np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


def _disk(scale: float) -> np.ndarray:
    y, x = _canvas()
    return (y - 48) ** 2 + (x - 48) ** 2 < (30 * scale) ** 2


def _square(scale: float) -> np.ndarray:
    y, x = _canvas()
    return (abs(y - 48) < 28 * scale) & (abs(x - 48) < 28 * scale)


def _plus(scale: float) -> np.ndarray:
    y, x = _canvas()
    return ((abs(y - 48) < 30 * scale) & (abs(x - 48) < 8 * scale)) | (
        (abs(x - 48) < 30 * scale) & (abs(y - 48) < 8 * scale))


def _triangle(scale: float) -> np.ndarray:
    y, x = _canvas()
    return (y < 48 + 28 * scale) & (y > 48 - 28 * scale) & (abs(x - 48) < (y - (48 - 28 * scale)) / 2)


def _ring(scale: float) -> np.ndarray:
    y, x = _canvas()
    far = (y - 48) ** 2 + (x - 48) ** 2
    return (far < (30 * scale) ** 2) & (far > (20 * scale) ** 2)


def _bar(scale: float) -> np.ndarray:
    y, x = _canvas()
    return (abs(y - 48) < 6 * scale) & (abs(x - 48) < 32 * scale)


def _tee(scale: float) -> np.ndarray:
    y, x = _canvas()
    return ((abs(y - 24) < 6 * scale) & (abs(x - 48) < 30 * scale)) | (
        (abs(x - 48) < 6 * scale) & (y > 24) & (y < 48 + 28 * scale))


def _ell(scale: float) -> np.ndarray:
    y, x = _canvas()
    return ((abs(x - 30) < 6 * scale) & (abs(y - 48) < 30 * scale)) | (
        (abs(y - (48 + 24 * scale)) < 6 * scale) & (x > 24) & (x < 48 + 26 * scale))


#: Two sets Unicode names: the four suits drawn black, and the six faces of a die.
SUITS = {0x2660: _plus, 0x2663: _disk, 0x2665: _triangle, 0x2666: _square}
DIE = {0x2680: _ring, 0x2681: _bar, 0x2682: _tee, 0x2683: _ell, 0x2684: _plus, 0x2685: _square}
FACES = {"one.ttf#0": 1.0, "two.ttf#0": 0.85}


def _made_up_fonts(faces: dict[str, float] = FACES, also: dict | None = None) -> DrawnSymbols:
    drawers = {**SUITS, **DIE, **(also or {})}
    rows = []
    for f, scale in enumerate(faces.values()):
        for code, shape in drawers.items():
            outline, lines = drawing_of(shape(scale))
            rows.append((code, f, outline, lines))
    rows.sort(key=lambda row: row[0])
    symbols = DrawnSymbols(
        codes=np.array([r[0] for r in rows], dtype=np.int32), face_of_row=np.array([r[1] for r in rows]),
        faces=list(faces), outlines=np.packbits(np.stack([r[2].reshape(-1) for r in rows]), axis=1),
        lines=np.stack([np.round(r[3].reshape(-1) / r[3].max() * 255) for r in rows]).astype(np.uint8))
    return symbols


def test_kinds_drawn_like_a_set_are_named_by_the_word_its_members_do_not_share() -> None:
    symbols = _made_up_fonts()
    inks = {"a": [_disk(0.7), _disk(0.9)], "b": [_plus(0.75), _plus(0.95)], "c": [_square(0.8)] * 2,
            "d": [_triangle(0.7), _triangle(0.9)]}

    naming = named_kinds(inks, symbols)

    assert naming is not None and naming.set_of == ("BLACK", "SUIT")
    assert naming.names == {"a": "club", "b": "spade", "c": "diamond", "d": "heart"}
    assert naming.given["a"] == ("club", "club")


def test_a_kind_is_named_only_where_two_fonts_give_it_the_same_member() -> None:
    symbols = _made_up_fonts({"one.ttf#0": 1.0})
    inks = {"a": [_disk(0.7)], "b": [_plus(0.8)], "c": [_square(0.8)], "d": [_triangle(0.8)]}

    naming = named_kinds(inks, symbols)

    assert naming is not None and naming.names == {}
    assert naming.given["a"] == ("club",)


def test_a_set_is_named_only_where_it_fits_better_than_any_other_set_fits_it() -> None:
    kinds = {"a": [_disk(0.8)] * 2, "b": [_plus(0.8)] * 2, "c": [_square(0.8)] * 2, "d": [_triangle(0.8)] * 2}
    alone = _made_up_fonts()
    # Another set Unicode names otherwise, drawn just as the suits are: kinds drawn so are as much one as the other.
    twin = {0x265A: _disk, 0x265B: _plus, 0x265C: _triangle, 0x265D: _square, 0x265E: _ring, 0x265F: _bar}
    beside_a_twin = _made_up_fonts(also=twin)

    named_alone = named_kinds(kinds, alone)
    named_beside_a_twin = named_kinds(kinds, beside_a_twin)

    assert named_alone is not None and named_alone.cleared
    assert named_beside_a_twin is not None and not named_beside_a_twin.cleared


def test_fewer_kinds_than_two_name_nothing() -> None:
    symbols = _made_up_fonts()

    assert named_kinds({"a": [_disk(0.8)]}, symbols) is None


def test_a_drawing_is_an_outline_and_lines_of_unit_length_and_nothing_where_there_is_no_ink() -> None:
    outline, lines = drawing_of(_ring(0.8))

    assert outline.shape == lines.shape == (named.SIDE, named.SIDE)
    assert outline[named.SIDE // 2, named.SIDE // 2]  # the ring's hole is filled in its outline
    assert np.linalg.norm(lines) == pytest.approx(1.0)
    assert drawing_of(np.zeros((40, 40), bool)) is None


def _sfnt_with_cmap(subtables: list[tuple[int, int, bytes]], *, pictures: bool = False) -> bytes:
    header = struct.pack(">HH", 0, len(subtables))
    records, bodies = b"", b""
    at = 4 + 8 * len(subtables)
    for platform, encoding, body in subtables:
        records += struct.pack(">HHI", platform, encoding, at + len(bodies))
        bodies += body
    cmap = header + records + bodies
    tables = 2 if pictures else 1
    start = 12 + 16 * tables
    directory = struct.pack(">4sIII", b"cmap", 0, start, len(cmap))
    if pictures:
        directory += struct.pack(">4sIII", b"sbix", 0, start + len(cmap), 0)
    return struct.pack(">IHHHH", 0x00010000, tables, 16, 0, 0) + directory + cmap


def _format_4() -> bytes:
    # U+2654..U+2656 to glyphs 1..3 by a delta; U+2657 through the glyph array, to glyph 0: not drawn.
    starts, ends = [0x2654, 0x2657, 0xFFFF], [0x2656, 0x2657, 0xFFFF]
    deltas, offsets = [1 - 0x2654, 0, 1], [0, 4, 0]
    body = struct.pack(">HHHHHHH", 4, 0, 0, 6, 0, 0, 0) + struct.pack(">3H", *ends) + b"\0\0"
    return body + struct.pack(">3H", *starts) + struct.pack(">3h", *deltas) + struct.pack(">3H", *offsets) + \
        struct.pack(">H", 0)


def _format_12() -> bytes:
    return struct.pack(">HHIII", 12, 0, 28, 0, 1) + struct.pack(">III", 0x1FA00, 0x1FA02, 7)


def _format_13() -> bytes:
    return struct.pack(">HHIII", 13, 0, 28, 0, 1) + struct.pack(">III", 0x2600, 0x26FF, 5)


def test_a_fonts_character_map_says_which_symbols_it_draws(tmp_path) -> None:
    font = tmp_path / "made.ttf"
    font.write_bytes(_sfnt_with_cmap([(3, 1, _format_4()), (3, 10, _format_12())]))

    assert codes_each_face_draws(font) == [{0x2654, 0x2655, 0x2656, 0x1FA00, 0x1FA01, 0x1FA02}]


def test_a_last_resort_map_of_a_whole_range_to_one_glyph_is_not_read(tmp_path) -> None:
    font = tmp_path / "last.otf"
    font.write_bytes(_sfnt_with_cmap([(0, 4, _format_13())]))

    assert codes_each_face_draws(font) == [set()]


def test_a_font_that_draws_its_glyphs_as_pictures_draws_nothing_here(tmp_path) -> None:
    font = tmp_path / "pictures.ttf"
    font.write_bytes(_sfnt_with_cmap([(3, 1, _format_4())], pictures=True))

    assert codes_each_face_draws(font) == [set()]


def test_each_face_of_a_collection_is_read(tmp_path) -> None:
    face = _sfnt_with_cmap([(0, 3, _format_4())])
    collection = b"ttcf" + struct.pack(">III", 0x00010000, 2, 20) + struct.pack(">I", 20 + len(face))
    # Each face's table offsets count from the file's start.
    first = face[:12] + struct.pack(">4sIII", b"cmap", 0, 20 + 28, len(face) - 28) + face[28:]
    second = face[:12] + struct.pack(">4sIII", b"cmap", 0, 20 + len(face) + 28, len(face) - 28) + face[28:]
    path = tmp_path / "two.ttc"
    path.write_bytes(collection + first + second)

    assert codes_each_face_draws(path) == [{0x2654, 0x2655, 0x2656}] * 2


def test_the_library_is_kept_and_read_back_as_it_was(tmp_path) -> None:
    symbols = _made_up_fonts()
    back = DrawnSymbols.from_bytes(symbols.as_bytes())

    assert np.array_equal(back.codes, symbols.codes) and back.faces == symbols.faces
    assert np.array_equal(back.outlines, symbols.outlines) and np.array_equal(back.lines, symbols.lines)


def test_names_her_drawings_give_stand_over_her_eyes_and_never_over_the_window() -> None:
    from core.agency.how_the_pieces_move import HowThePiecesMove

    learned = HowThePiecesMove(rows=2, columns=3, start={})
    cells = {(0, 0): (0, "a"), (1, 0): (1, "a"), (0, 1): (0, "b"), (1, 1): (1, "b"), (0, 2): (0, "c"),
             (1, 2): (1, "c")}
    learned.names, learned.named_by = {"a": "queen", "b": "rook", "c": "bishop"}, {"a": "told apart", "b": "shown",
                                                                                     "c": "told apart"}

    learned.names_observed_at(cells, {(0, 0): "king", (1, 0): "king", (0, 1): "pawn", (1, 1): "pawn"},
                              preserve_existing=True, by="drawn like", outranks=("told apart",))

    assert learned.names == {"a": "king", "b": "rook", "c": "bishop"}
    assert learned.named_by == {"a": "drawn like", "b": "shown", "c": "told apart"}


def test_the_game_begins_with_names_from_her_drawings_and_her_eyes_read_only_the_rest(monkeypatch) -> None:
    from core.skills import screen_pursuit_names_for_her_kinds as naming_them

    seat = SimpleNamespace(start={(0, 0): (0, "a"), (1, 0): (1, "a"), (0, 1): (0, "b"), (1, 1): (1, "b")},
                           drawn_opening_labels={}, visual_opening_labels={})
    naming = named.Naming(set_of=("BLACK", "SUIT"), fit=0.9, bar=0.7, names={"a": "club"},
                          given={"a": ("club", "club"), "b": ("heart", "spade")})
    asked: dict = {}

    async def eyes(seat, picture, known):
        asked.update(known=known)
        return {(0, 1): ("spade", "spade")}

    monkeypatch.setattr(naming_them, "named_by_their_drawings", lambda seat, picture: naming)
    monkeypatch.setattr(naming_them, "object_names_from_appearance", eyes)
    monkeypatch.setattr(naming_them, "named_by_what_is_written", lambda learned, naming: {})

    asyncio.run(naming_them.names_for_her_kinds("app", seat, None, set(), SimpleNamespace(named_by={})))

    assert seat.drawn_opening_labels == {(0, 0): "club", (1, 0): "club"}
    assert asked == {"known": {"a"}}
    assert seat.visual_opening_labels == {(0, 1): ("spade", "spade")}

    # What is written of how each goes names the rest before her eyes are asked, and never what its drawing named.
    monkeypatch.setattr(naming_them, "named_by_what_is_written", lambda learned, naming: {"a": "heart", "b": "spade"})
    asyncio.run(naming_them.names_for_her_kinds("app", seat, None, set(), SimpleNamespace(named_by={})))
    assert seat.written_opening_labels == {(0, 1): "spade", (1, 1): "spade"} and asked == {"known": {"a", "b"}}
