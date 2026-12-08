"""Names for kinds drawn alike, from the named symbols the fonts on this machine draw.

Unicode names every symbol it holds. Symbols that belong together share every word of their names but one (WHITE CHESS
KING beside WHITE CHESS QUEEN, BLACK SPADE SUIT beside BLACK HEART SUIT), or stand together in a run of one-word names
(the signs of the zodiac). Kinds drawn in one hand, the pieces of a set or the icons of a family, are read as one such
set of symbols in two stages. Nothing here knows what any of them is.

Which set they are: every drawing of each kind is set beside every symbol each font draws, by its outline and its lines,
and the set whose members, one to each kind, are most alike to the kinds is the one. It must be more alike to them than
any other set Unicode draws, with no member and no name in common, is to it: a set no more alike to the kinds than
strangers are to it names nothing.

Which member is which kind: each font that draws every member matched is asked alone. The kinds are read against
what that font draws, and the font chooses its own best set and matches its members to the kinds. A kind is named where
two fonts or more were asked and every one gives it the same word as the whole library did, the word its member does
not share with the rest of its set.

Measured 8 December 2026 on 67 sets of drawn kinds from four open libraries (44 piece sets, and suits, dice, zodiac
signs, notes, gender signs and weather from three icon families), split before any was read: 37 kinds for development,
266 held out. Held out, 59 were named right and one wrong (a sign of the zodiac named for a planet beside it in a
one-word run); the rest were left unnamed. Dice are named by nothing: squared letters fit them better than dice do.
Measured on development and not kept: each kind's height beside its set's (22 right, 0 wrong, against 30 and 1),
and members matched point by point by shape context (Belongie, Malik and Puzicha, IEEE PAMI 24(4), 2002), plain (39
right, 5 wrong) and with each point weighed by how unlike it is to the other members (37 right, 5 wrong). Shape context
named every piece of three sets with every font agreeing, and with every font agreeing swapped the king and queen, and
the bishop and pawn, of a fourth. The pieces of En Croissant's staunty set are named by nothing: its king and queen are each drawn more like
the other's symbol.
"""

from __future__ import annotations

import functools
import io
import json
import logging
import os
import struct
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("Aura.KindsNamedByDrawnSymbols")

__all__ = ["DrawnSymbols", "Naming", "drawing_of", "drawn_symbols", "named_apart", "named_kinds"]

#: The grid a drawing is compared on whole, cells to a side.
SIDE = 32
#: The size a font's symbol is drawn at, in pixels.
DRAWN_AT = 96
#: Fonts that must give a kind the same member for it to be named: one font is one hand.
FONTS_AGREEING = 2
#: Library rows scored at once, so that no more of them are held as numbers together.
_CHUNK = 4096
#: Changed whenever what the library keeps changes, so a kept one is built again.
_FORMAT = 1


def drawing_of(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """A drawing as two pictures on a SIDE-square grid fitted to it: its outline filled, and every line in it (where
    ink begins or ends), softened by one cell so near lines meet, of unit length. None where there is no ink."""
    from PIL import Image
    from scipy import ndimage

    ink = np.asarray(ink, dtype=bool)
    filled = ndimage.binary_fill_holes(ink)
    ys, xs = np.nonzero(filled)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    high, wide = y1 - y0, x1 - x0
    side = max(high, wide)
    oy, ox = (side - high) // 2, (side - wide) // 2
    fill = np.zeros((side, side), bool)
    fill[oy:oy + high, ox:ox + wide] = filled[y0:y1, x0:x1]
    drawn = np.zeros((side, side), bool)
    drawn[oy:oy + high, ox:ox + wide] = ink[y0:y1, x0:x1]
    edges = drawn & ~ndimage.binary_erosion(drawn)
    outline = np.asarray(Image.fromarray(fill.astype(np.uint8) * 255).resize((SIDE, SIDE), Image.BILINEAR)) > 127
    lines = np.asarray(Image.fromarray(edges.astype(np.float32)).resize((SIDE, SIDE), Image.BOX), dtype=np.float32)
    lines = ndimage.gaussian_filter(lines, 1.0)
    length = float(np.linalg.norm(lines))
    return (outline, lines / length) if length > 0 else None


# What a font draws.

def _font_files() -> list[Path]:
    """Every font file in the places this machine's fonts are kept."""
    home = Path.home()
    places = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library/Fonts", Path("/usr/share/fonts"),
              Path("/usr/local/share/fonts"), home / ".fonts", home / ".local/share/fonts",
              Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
    found: set[Path] = set()
    for place in places:
        if place.is_dir():
            found.update(p for p in place.rglob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc") and p.is_file())
    return sorted(found)


def _cmap_4(data: bytes, at: int) -> set[int]:
    segments = struct.unpack_from(">H", data, at + 6)[0] // 2
    ends = struct.unpack_from(f">{segments}H", data, at + 14)
    starts_at = at + 16 + 2 * segments
    starts = struct.unpack_from(f">{segments}H", data, starts_at)
    deltas = struct.unpack_from(f">{segments}h", data, starts_at + 2 * segments)
    ranges_at = starts_at + 4 * segments
    ranges = struct.unpack_from(f">{segments}H", data, ranges_at)
    drawn = set()
    for i, (start, end, delta, offset) in enumerate(zip(starts, ends, deltas, ranges, strict=True)):
        if start == 0xFFFF:
            continue
        for code in range(start, end + 1):
            if offset == 0:
                glyph = (code + delta) & 0xFFFF
            else:
                where = ranges_at + 2 * i + offset + 2 * (code - start)
                if where + 2 > len(data):
                    continue
                glyph = struct.unpack_from(">H", data, where)[0]
                glyph = (glyph + delta) & 0xFFFF if glyph else 0
            if glyph:
                drawn.add(code)
    return drawn


def _cmap_12(data: bytes, at: int) -> set[int]:
    drawn = set()
    for group in range(struct.unpack_from(">I", data, at + 12)[0]):
        start, end, glyph = struct.unpack_from(">III", data, at + 16 + 12 * group)
        drawn.update(range(start + (1 if glyph == 0 else 0), end + 1))
    return drawn


def codes_each_face_draws(path: Path) -> list[set[int]]:
    """The code points each face of a font file draws a glyph of its own for, read from its character map (OpenType
    'cmap', formats 4 and 12, from its Unicode tables). Format 13 maps a whole range to one glyph, as a last-resort
    font does for every code point it has no drawing of, and is not read. A face that draws its glyphs as pictures
    ('sbix' or 'CBDT' bitmaps, as colour emoji are) draws nothing here: a picture's ink is its colours, not its
    lines."""
    data = path.read_bytes()
    faces = list(struct.unpack_from(f">{struct.unpack_from('>I', data, 8)[0]}I", data, 12)) if data[:4] == b"ttcf" \
        else [0]
    out = []
    for face in faces:
        drawn: set[int] = set()
        tables = {}
        for i in range(struct.unpack_from(">H", data, face + 4)[0]):
            tag, _check, offset, _length = struct.unpack_from(">4sIII", data, face + 12 + 16 * i)
            tables[tag] = offset
        at = tables.get(b"cmap")
        if at is not None and not {b"sbix", b"CBDT"} & set(tables):
            for i in range(struct.unpack_from(">H", data, at + 2)[0]):
                platform, encoding, offset = struct.unpack_from(">HHI", data, at + 4 + 8 * i)
                # Unicode's own platform but for its variation sequences, and Windows' Unicode tables.
                if not (platform == 0 and encoding != 5 or (platform, encoding) in ((3, 1), (3, 10))):
                    continue
                form = struct.unpack_from(">H", data, at + offset)[0]
                drawn |= _cmap_4(data, at + offset) if form == 4 else _cmap_12(data, at + offset) if form == 12 \
                    else set()
        out.append(drawn)
    return out


def _symbol_codes() -> list[int]:
    return [c for c in range(0x110000) if unicodedata.category(chr(c)) == "So"]


@functools.lru_cache(maxsize=4)
def _face(path: str, index: int) -> Any:
    from PIL import ImageFont

    return ImageFont.truetype(path, DRAWN_AT, index=index)


def _drawn_by(path: Path, index: int, code: int) -> np.ndarray | None:
    """``code`` as face ``index`` of ``path`` draws it, as ink, or None where the face will not draw it."""
    from PIL import Image, ImageDraw

    try:
        font = _face(str(path), index)
        image = Image.new("L", (2 * DRAWN_AT, 2 * DRAWN_AT), 0)
        ImageDraw.Draw(image).text((DRAWN_AT // 2, DRAWN_AT // 2), chr(code), font=font, fill=255)
    except (OSError, ValueError):
        return None
    ink = np.asarray(image) > 127
    return ink if ink.any() else None


def _made_of(fonts: Sequence[Path]) -> str:
    """What a library is built from: its fonts as they stand, and the Unicode this Python names symbols by."""
    stood = []
    for path in fonts:
        try:
            stat = path.stat()
        except OSError:
            continue
        stood.append([str(path), stat.st_size, int(stat.st_mtime)])
    return json.dumps({"format": _FORMAT, "unicode": unicodedata.unidata_version, "fonts": stood})


# The library.

@dataclass
class DrawnSymbols:
    """Every symbol each font draws, as an outline and lines on the SIDE grid, rows in order of code point."""

    codes: np.ndarray
    face_of_row: np.ndarray
    faces: list[str]
    outlines: np.ndarray
    lines: np.ndarray
    made_of: str = ""
    _families: list | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.unique, self.starts = np.unique(self.codes, return_index=True)
        self.column_of_row = np.searchsorted(self.unique, self.codes)
        self.column = {int(c): i for i, c in enumerate(self.unique)}
        files = [face.rsplit("#", 1)[0] for face in self.faces]
        self.witnesses = sorted(set(files))
        index = {w: i for i, w in enumerate(self.witnesses)}
        self.witness_of_row = np.array([index[files[f]] for f in self.face_of_row], dtype=np.int32)
        self.area = np.concatenate([np.unpackbits(self.outlines[s:s + _CHUNK], axis=1)[:, :SIDE * SIDE].sum(1)
                                    for s in range(0, len(self.codes), _CHUNK)] or [np.zeros(0)]).astype(np.float32)

    @classmethod
    def built(cls, fonts: Sequence[Path] | None = None, codes: Sequence[int] | None = None) -> DrawnSymbols:
        """Drawn from ``fonts`` (every font file here by default), of ``codes`` (every symbol Unicode names)."""
        fonts = list(_font_files() if fonts is None else fonts)
        wanted = set(_symbol_codes() if codes is None else codes)
        rows: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        faces: list[str] = []
        for path in fonts:
            try:
                each = codes_each_face_draws(path)
            except (OSError, struct.error) as exc:
                logger.debug("font %s was not read: %s", path, exc)
                continue
            for index, drawn in enumerate(each):
                for code in sorted(drawn & wanted):
                    ink = _drawn_by(path, index, code)
                    drawing = drawing_of(ink) if ink is not None else None
                    if drawing is None:
                        continue
                    if not faces or faces[-1] != f"{path}#{index}":
                        faces.append(f"{path}#{index}")
                    rows.append((code, len(faces) - 1, *drawing))
        rows.sort(key=lambda row: row[0])
        outlines = np.packbits(np.stack([r[2].reshape(-1) for r in rows]), axis=1) if rows else \
            np.zeros((0, SIDE * SIDE // 8), np.uint8)
        lines = np.stack([np.round(r[3].reshape(-1) / max(float(r[3].max()), 1e-9) * 255) for r in rows]).astype(
            np.uint8) if rows else np.zeros((0, SIDE * SIDE), np.uint8)
        return cls(codes=np.array([r[0] for r in rows], dtype=np.int32),
                   face_of_row=np.array([r[1] for r in rows], dtype=np.int32), faces=faces, outlines=outlines,
                   lines=lines, made_of=_made_of(fonts))

    def as_bytes(self) -> bytes:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, codes=self.codes, face_of_row=self.face_of_row, faces=np.array(self.faces),
                            outlines=self.outlines, lines=self.lines, made_of=np.array(self.made_of))
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> DrawnSymbols:
        kept = np.load(io.BytesIO(data), allow_pickle=False)
        return cls(codes=kept["codes"], face_of_row=kept["face_of_row"], faces=[str(f) for f in kept["faces"]],
                   outlines=kept["outlines"], lines=kept["lines"], made_of=str(kept["made_of"]))

    def _chunk(self, start: int) -> tuple[np.ndarray, np.ndarray]:
        outlines = np.unpackbits(self.outlines[start:start + _CHUNK], axis=1)[:, :SIDE * SIDE].astype(np.float32)
        lines = self.lines[start:start + _CHUNK].astype(np.float32)
        return outlines, lines / np.maximum(np.linalg.norm(lines, axis=1, keepdims=True), 1e-9)

    def alike(self, outlines: np.ndarray, lines: np.ndarray) -> np.ndarray:
        """(rows, drawings): how alike each library row is to each drawing, the mean of their outlines' overlap over
        their union and their lines' cosine, the better of each drawing as drawn and mirrored."""
        given = len(outlines)
        mirrored_o = outlines.reshape(given, SIDE, SIDE)[:, :, ::-1].reshape(given, -1)
        mirrored_l = lines.reshape(given, SIDE, SIDE)[:, :, ::-1].reshape(given, -1)
        out = np.empty((len(self.codes), given), np.float32)
        for start in range(0, len(self.codes), _CHUNK):
            rows_o, rows_l = self._chunk(start)
            area = self.area[start:start + _CHUNK, None]
            best = None
            for drawn, ruled in ((outlines, lines), (mirrored_o, mirrored_l)):
                shared = rows_o @ drawn.T
                overlap = shared / np.maximum(area + drawn.sum(1)[None, :] - shared, 1.0)
                score = (overlap + rows_l @ ruled.T) / 2
                best = score if best is None else np.maximum(best, score)
            out[start:start + _CHUNK] = best
        return out

    def families(self) -> list[tuple[tuple, list[int], list[str], np.ndarray]]:
        """Sets of symbols drawn here: (key, codes, the word each member does not share, their columns)."""
        if self._families is None:
            present = {int(c) for c in self.unique}
            grouped: dict[tuple, dict[int, str]] = defaultdict(dict)
            for code in present:
                words = unicodedata.name(chr(code), "").split()
                if len(words) < 2:
                    continue
                for i in range(len(words)):
                    grouped[("T", len(words), i, tuple(words[:i] + words[i + 1:]))][code] = words[i]
            run: list[int] = []
            for code in [*_symbol_codes(), None]:
                if code is not None and len(unicodedata.name(chr(code), "").split()) == 1:
                    run.append(code)
                    continue
                if len([c for c in run if c in present]) >= 2:
                    grouped[("R", run[0], run[-1])] = {c: unicodedata.name(chr(c)) for c in run if c in present}
                run = []
            self._families = [(key, sorted(members), [members[c] for c in sorted(members)],
                               np.array([self.column[c] for c in sorted(members)]))
                              for key, members in grouped.items() if len(members) >= 2]
        return self._families

    def faces_drawing(self, columns: Sequence[int]) -> dict[int, list[tuple[int, str]]]:
        """{witness: [(member, face)] for each member of ``columns`` that witness draws}."""
        ends = np.append(self.starts[1:], len(self.codes))
        out: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for member, column in enumerate(columns):
            seen: set[int] = set()
            for row in range(self.starts[column], ends[column]):
                witness = int(self.witness_of_row[row])
                if witness not in seen:
                    seen.add(witness)
                    out[witness].append((member, self.faces[int(self.face_of_row[row])]))
        return out


@dataclass(frozen=True)
class Naming:
    """What a set of kinds was read as: the set (the words its members share, or the first and last of its run), how
    alike it was and the bar it had to pass, the kinds named, and for every kind the member each font gave it."""

    set_of: tuple[str, ...]
    fit: float
    bar: float
    names: dict[str, str]
    given: dict[str, tuple[str, ...]]

    @property
    def cleared(self) -> bool:
        return self.fit > self.bar


def _best_family(symbols: DrawnSymbols, alike: np.ndarray, keys: Sequence[str], drawn: np.ndarray | None = None
                 ) -> tuple[float, tuple, dict[str, str], np.ndarray] | None:
    """(fit, family, {kind: the word of the member matched to it}, the columns matched) for the set whose members, one
    to each kind, are most alike to the kinds, among the sets with as many members in ``drawn`` (every column, by
    default) as there are kinds."""
    from scipy.optimize import linear_sum_assignment

    best = None
    for family in symbols.families():
        _key, _codes, words, columns = family
        keep = np.ones(len(columns), bool) if drawn is None else drawn[columns]
        if keep.sum() < len(keys):
            continue
        sub = alike[:, columns[keep]]
        rows, picked = linear_sum_assignment(-sub)
        fit = float(sub[rows, picked].mean())
        if best is None or fit > best[0]:
            kept = [word for word, held in zip(words, keep, strict=True) if held]
            best = (fit, family, {keys[i]: kept[j].casefold() for i, j in zip(rows, picked, strict=True)},
                    columns[keep][picked])
    return best


def _bar(symbols: DrawnSymbols, family: tuple, count: int) -> float:
    """How alike the best other set Unicode draws, with no member and no name in common, is to ``family``: the mean of
    the ``count`` best pairs of a one-to-one matching of its members with the family's."""
    from scipy.optimize import linear_sum_assignment

    _key, _codes, words, columns = family
    rows = np.nonzero(np.isin(symbols.column_of_row, columns))[0]
    outlines = np.stack([np.unpackbits(symbols.outlines[r])[:SIDE * SIDE] for r in rows]).astype(np.float32)
    lines = symbols.lines[rows].astype(np.float32)
    lines /= np.maximum(np.linalg.norm(lines, axis=1, keepdims=True), 1e-9)
    by_row = symbols.alike(outlines, lines)
    by_code = np.maximum.reduceat(by_row, symbols.starts, axis=0)
    member_of = symbols.column_of_row[rows]
    alike = np.stack([by_code[:, member_of == c].max(axis=1) for c in columns], axis=1)
    own = set(words)
    top = 0.0
    for other in symbols.families():
        _, other_codes, other_words, other_columns = other
        if len(other_codes) < count or set(other_columns) & set(columns) or own & set(other_words):
            continue
        sub = alike[other_columns]
        picked_rows, picked = linear_sum_assignment(-sub)
        pairs = np.sort(sub[picked_rows, picked])[::-1][:count]
        if len(pairs) == count:
            top = max(top, float(pairs.mean()))
    return top


def _given_by_each_font(symbols: DrawnSymbols, by_row: np.ndarray, keys: Sequence[str], matched: np.ndarray
                        ) -> dict[str, list[str]]:
    """{kind: [the word each font gives it]}, from each font that draws every member matched to the kinds: the kinds
    read against what that font alone draws, and the font's own best set chosen."""
    given: dict[str, list[str]] = {k: [] for k in keys}
    for witness in range(len(symbols.witnesses)):
        rows = np.nonzero(symbols.witness_of_row == witness)[0]
        drawn = np.zeros(len(symbols.unique), bool)
        drawn[symbols.column_of_row[rows]] = True
        if drawn[matched].sum() < len(keys):
            continue
        alike = np.full((len(keys), len(symbols.unique)), -np.inf, np.float32)
        for i in range(len(keys)):
            np.maximum.at(alike[i], symbols.column_of_row[rows], by_row[i][rows])
        own = _best_family(symbols, alike, keys, drawn)
        for k in keys:
            given[k].append(own[2][k] if own is not None else "")
    return given


def named_kinds(inks: Mapping[str, Sequence[np.ndarray]], symbols: DrawnSymbols | None = None) -> Naming | None:
    """The kinds in ``inks`` (each kind's drawings, as ink) read as one set of the symbols in ``symbols`` (every
    symbol the fonts here draw, by default). None where no set has as many members as there are kinds."""
    symbols = symbols if symbols is not None else drawn_symbols()
    drawings = {k: [d for d in (drawing_of(ink) for ink in inks[k]) if d is not None] for k in inks}
    keys = [k for k in inks if drawings[k]]
    if len(keys) < 2 or not len(symbols.codes):
        return None
    by_row = []
    for k in keys:
        outlines = np.stack([o.reshape(-1) for o, _ in drawings[k]]).astype(np.float32)
        lines = np.stack([ruled.reshape(-1) for _, ruled in drawings[k]]).astype(np.float32)
        by_row.append(symbols.alike(outlines, lines).mean(axis=1))
    by_row = np.stack(by_row)
    best = _best_family(symbols, np.maximum.reduceat(by_row, symbols.starts, axis=1), keys)
    if best is None:
        return None
    fit, family, matched_words, matched = best
    bar = _bar(symbols, family, len(keys))
    key = family[0]
    set_of = key[3] if key[0] == "T" else (unicodedata.name(chr(key[1])), unicodedata.name(chr(key[2])))
    if fit <= bar:
        # A set no more alike to the kinds than another set is to it names nothing, and no font is asked of it.
        return Naming(set_of=tuple(set_of), fit=fit, bar=bar, names={}, given={})
    given = _given_by_each_font(symbols, by_row, keys, matched)
    names = {k: word for k, word in matched_words.items()
             if len(given[k]) >= FONTS_AGREEING and set(given[k]) == {word}}
    return Naming(set_of=tuple(set_of), fit=fit, bar=bar, names=names, given={k: tuple(v) for k, v in given.items()})


def _set_aside() -> None:
    # The lowest priority there is: the work takes only what her play leaves of the machine.
    os.nice(19)


def named_apart(inks: Mapping[str, Sequence[np.ndarray]]) -> Naming | None:
    """``named_kinds`` worked out in a process of its own at the lowest priority. Reading a set is seconds of Python,
    and building the library the first time is minutes; in a thread beside her it would hold the interpreter lock her
    eyes need (core/agency/what_can_happen_worked_out_apart.py). It blocks until the process answers: call it off the
    event loop."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_set_aside) as pool:
        return pool.submit(named_kinds, {kind: list(drawn) for kind, drawn in inks.items()}).result()


def _kept_at() -> Path:
    from core.config import config

    return Path(config.paths.data_dir) / "perception" / "drawn_symbols.npz"


def drawn_symbols() -> DrawnSymbols:
    """The library as the fonts here stand: read back where it was kept from them, built and kept where it was not.
    Building draws every symbol every font here draws, which takes minutes: call it off the event loop."""
    path = _kept_at()
    fonts = _font_files()
    try:
        kept = DrawnSymbols.from_bytes(path.read_bytes())
        if kept.made_of == _made_of(fonts):
            return kept
    except (OSError, ValueError, KeyError) as exc:
        logger.debug("no library of drawn symbols kept at %s: %s", path, type(exc).__name__)
    symbols = DrawnSymbols.built(fonts)
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    gateway = get_file_write_gateway()
    with local_internal_governed_scope("perception.drawn_symbols", domain="file_write", receipt_prefix="drawn-symbols"):
        gateway.ensure_directory(path.parent, source="perception.drawn_symbols")
        gateway.write_bytes(path, symbols.as_bytes(), source="perception.drawn_symbols")
    logger.info("drew %d symbols in %d faces of %d fonts, kept at %s", len(symbols.codes), len(symbols.faces),
                len(symbols.witnesses), path)
    return symbols

