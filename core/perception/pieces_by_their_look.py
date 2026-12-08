"""Pieces told apart by their look: the squares of a board, which side stands on each, and which pieces look alike.

A person who sits down at a board they have never seen sees three things before they know the game: where the squares
are, which pieces are whose (one side light, the other dark, or any two colours), and which pieces are the same kind
(the four on the corners look alike, so do the eight in a row in front). Which kind is which, and what each may do,
comes after, from the rules they know and where each kind stands at the start (core/agency/pieces_by_their_kind.py).

The squares are found as squares, not as edges: a board's empty squares are regions of one flat colour, all of one
size, on one lattice. Where pieces stand the ground still shows at the square's corners, so a square is on the board
where its corners are ground. LIVE-like 19 November 2026: the edge comb of core/perception/a_board_seen.py read En
Croissant's board as nine by nine (the panel beside it added an edge at the board's spacing) and a smaller window of it
as three by six.

A piece is what differs from the ground of its own square, measured against that square's corners, so a square tinted
for the last move is read against its own tint; its silhouette, holes filled, is its look. Two pieces of one kind look
alike whatever their side, so looks are compared as silhouettes and sides by colour. How alike two looks must be to be
one kind is not a constant: it is the widest gap in how far apart the looks on this board are.

Nothing here knows a game, a piece set or a colour scheme.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.verify import invariant

logger = logging.getLogger("Aura.PiecesByTheirLook")

__all__ = ["Lattice", "Looks", "PiecesSeen", "drawn_on", "squares_of_one_ground"]

#: The fewest squares a side of a board has, and the most.
FEWEST, MOST = 3, 19
#: Colour levels per channel when telling flat regions apart: flat ground differs by less than one level.
LEVELS_SHIFT = 3
#: How many of the most common flat colours are looked at for squares.
COLOURS_LOOKED_AT = 10
#: How unlike its ground a pixel must be to belong to a piece, in the largest channel difference.
UNLIKE_GROUND = 36
#: The smallest share of a square a piece covers; a move hint drawn on an empty square covers less.
A_PIECE_COVERS = 0.06
#: The side of the grid a look is compared on.
LOOK_SIDE = 24
#: What a kept look begins with where it is packed; a look kept before, unpacked, has none (base64 holds no colon).
_PACKED = "z:"
#: The longest side a picture is read at; a larger one is halved first.
READ_AT_MOST = 1800


@dataclass(frozen=True)
class Lattice:
    """Where a picture is ruled into squares: the left and top of the board, a square's width and height, in the
    picture's pixels, and how many columns and rows."""

    left: float
    top: float
    width: float
    height: float
    columns: int
    rows: int

    def centre(self, row: int, column: int) -> tuple[float, float]:
        return self.left + (column + 0.5) * self.width, self.top + (row + 0.5) * self.height

    def square(self, picture: np.ndarray, row: int, column: int) -> np.ndarray:
        x0 = int(round(self.left + column * self.width))
        y0 = int(round(self.top + row * self.height))
        return picture[y0:y0 + int(self.height), x0:x0 + int(self.width)]


def _halved(picture: np.ndarray) -> tuple[np.ndarray, int]:
    factor = 1
    while max(picture.shape[:2]) > READ_AT_MOST:
        tall, wide = (picture.shape[0] // 2) * 2, (picture.shape[1] // 2) * 2
        picture = picture[:tall:2, :wide:2]
        factor *= 2
    return picture, factor


def _flat_squares(picture: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Regions of one flat colour shaped like squares: left, top, width, height."""
    from scipy import ndimage

    levels = np.asarray(picture[..., :3], dtype=np.int32) >> LEVELS_SHIFT
    code = (levels[..., 0] << 16) | (levels[..., 1] << 8) | levels[..., 2]
    flat = np.zeros(code.shape, bool)
    flat[:-1, :-1] = (code[:-1, :-1] == code[:-1, 1:]) & (code[:-1, :-1] == code[1:, :-1])
    if not flat.any():
        return []
    values, counts = np.unique(code[flat], return_counts=True)
    found: list[tuple[int, int, int, int]] = []
    for value in values[np.argsort(counts)[::-1][:COLOURS_LOOKED_AT]]:
        mask = code == value
        labels, count = ndimage.label(mask)
        if not count:
            continue
        sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
        for index, where in enumerate(ndimage.find_objects(labels)):
            if where is None:
                continue
            tall, wide = where[0].stop - where[0].start, where[1].stop - where[1].start
            if min(tall, wide) < 8 or abs(tall - wide) > 0.12 * max(tall, wide):
                continue
            if sizes[index] < 0.25 * tall * wide:
                continue
            found.append((where[1].start, where[0].start, wide, tall))
    return found


def _ground_of(square: np.ndarray) -> np.ndarray:
    """The colour of a square's ground, from its four corners."""
    side = min(square.shape[:2])
    inset, patch = max(1, side // 30), max(2, side // 12)
    corners = [square[inset:inset + patch, inset:inset + patch],
               square[inset:inset + patch, -inset - patch:-inset],
               square[-inset - patch:-inset, inset:inset + patch],
               square[-inset - patch:-inset, -inset - patch:-inset]]
    return np.median(np.concatenate([c.reshape(-1, c.shape[-1])[:, :3] for c in corners]).astype(np.float32), axis=0)


def _corners_flat(square: np.ndarray) -> bool:
    """Whether a square's corners are one flat ground, as a board square's are."""
    side = min(square.shape[:2])
    inset, patch = max(1, side // 30), max(2, side // 12)
    corners = [square[inset:inset + patch, inset:inset + patch],
               square[inset:inset + patch, -inset - patch:-inset],
               square[-inset - patch:-inset, inset:inset + patch],
               square[-inset - patch:-inset, -inset - patch:-inset]]
    means = [c.reshape(-1, c.shape[-1])[:, :3].astype(np.float32).mean(axis=0) for c in corners]
    spread = [float(c.reshape(-1, c.shape[-1])[:, :3].astype(np.float32).std(axis=0).max()) for c in corners]
    return max(spread) < 6.0 and max(float(np.abs(m - means[0]).max()) for m in means) < 12.0


def _spacing(starts: np.ndarray, size: float) -> float:
    """How far apart things that start at ``starts`` stand, near ``size``: the median step between neighbouring
    starts that is about one size, refined over the whole run by the steps of several sizes."""
    distinct = np.unique(np.round(starts))
    if len(distinct) < 2 or size <= 0:
        return size
    steps = np.diff(distinct)
    near = steps[(steps > 0.6 * size) & (steps < 1.5 * size)]
    if not len(near):
        return size
    step = float(np.median(near))
    # Over the whole run: the span between the first and last start, in steps.
    span = float(distinct[-1] - distinct[0])
    count = round(span / step)
    return span / count if count else step


def squares_of_one_ground(picture: np.ndarray) -> Lattice | None:
    """The board in a picture, found from its squares: the size most flat square regions share, the lattice they lie
    on, and its extent, grown or trimmed to the squares whose corners are flat ground; None where there is none."""
    picture = np.asarray(picture)
    if picture.ndim != 3 or min(picture.shape[:2]) < FEWEST * 8:
        return None
    small, factor = _halved(picture)
    boxes = _flat_squares(small)
    if len(boxes) < FEWEST * 2:
        return None
    widths = np.array([b[2] for b in boxes])
    tally = np.bincount(widths)
    near = np.convolve(tally, np.ones(5, dtype=int), mode="same")
    size = int(near.argmax())
    kept = [b for b in boxes if abs(b[2] - size) <= max(2, 0.08 * size) and abs(b[3] - size) <= max(2, 0.08 * size)]
    if len(kept) < FEWEST * 2:
        return None
    xs = np.array([b[0] for b in kept], float)
    ys = np.array([b[1] for b in kept], float)
    # A square's size is how far apart squares stand, not how big the flat inside of one is: LIVE 20 November 2026
    # En Croissant's squares stood every 52 pixels and their flat insides were 51 tall, and a board measured by the
    # inside drifted a pixel a row until its edge rows were missed.
    width = _spacing(xs, float(np.median([b[2] for b in kept])))
    height = _spacing(ys, float(np.median([b[3] for b in kept])))
    x_phase = float(np.median(np.mod(xs, width)))
    y_phase = float(np.median(np.mod(ys, height)))
    columns = np.round((xs - x_phase) / width).astype(int)
    rows = np.round((ys - y_phase) / height).astype(int)

    def square_at(row: int, column: int) -> np.ndarray | None:
        x0, y0 = x_phase + column * width, y_phase + row * height
        if x0 < 0 or y0 < 0 or x0 + width > small.shape[1] or y0 + height > small.shape[0]:
            return None
        square = small[int(round(y0)):int(round(y0 + height)), int(round(x0)):int(round(x0 + width))]
        return square if square.size else None

    # The ground of each of the two colours squares come in by turns, from the flat squares found: a board's own
    # squares have it at their corners, and the flat page around a board does not.
    grounds: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
        square = square_at(row, column)
        if square is not None:
            grounds[(row + column) % 2].append(_ground_of(square))
    ground = {parity: np.median(np.stack(found), axis=0) for parity, found in grounds.items() if found}
    if not ground:
        return None
    if len(ground) == 1:
        ground[1 - next(iter(ground))] = next(iter(ground.values()))

    def on_board(row: int, column: int) -> bool:
        square = square_at(row, column)
        return (square is not None and _corners_flat(square)
                and float(np.abs(_ground_of(square) - ground[(row + column) % 2]).max()) <= UNLIKE_GROUND / 2)

    # The board is the largest run of such squares joined side to side, from the lattice the flat squares lie on.
    reach = MOST
    r_lo, r_hi = int(rows.min()) - reach, int(rows.max()) + reach
    c_lo, c_hi = int(columns.min()) - reach, int(columns.max()) + reach
    on = {(r, c) for r in range(r_lo, r_hi + 1) for c in range(c_lo, c_hi + 1) if on_board(r, c)}
    best: set[tuple[int, int]] = set()
    unseen = set(on)
    while unseen:
        first = unseen.pop()
        group, frontier = {first}, [first]
        while frontier:
            r, c = frontier.pop()
            for nxt in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nxt in unseen:
                    unseen.discard(nxt)
                    group.add(nxt)
                    frontier.append(nxt)
        if len(group) > len(best):
            best = group
    if not best:
        return None
    r0, r1 = min(r for r, _ in best), max(r for r, _ in best)
    c0, c1 = min(c for _, c in best), max(c for _, c in best)
    n_columns, n_rows = c1 - c0 + 1, r1 - r0 + 1
    if not (FEWEST <= n_columns <= MOST and FEWEST <= n_rows <= MOST):
        return None
    # A board is filled with its squares; a scatter of icons of one size is not.
    if len(best) < 0.75 * n_columns * n_rows:
        return None
    return Lattice(left=(x_phase + c0 * width) * factor, top=(y_phase + r0 * height) * factor,
                   width=width * factor, height=height * factor, columns=n_columns, rows=n_rows)


def drawn_on(square: np.ndarray) -> np.ndarray:
    """What is drawn on a square: every pixel unlike its ground, lines and fill alike."""
    return np.abs(square[..., :3].astype(np.float32) - _ground_of(square)).max(axis=2) > UNLIKE_GROUND


def _silhouette(square: np.ndarray) -> np.ndarray | None:
    """What stands on a square, as a filled silhouette, or None where it is empty."""
    from scipy import ndimage

    filled = ndimage.binary_fill_holes(drawn_on(square))
    labels, count = ndimage.label(filled)
    if not count:
        return None
    sizes = ndimage.sum(filled, labels, index=np.arange(1, count + 1))
    largest = labels == (1 + int(np.argmax(sizes)))
    return largest if largest.sum() >= A_PIECE_COVERS * largest.size else None


def _against_the_empty(square: np.ndarray, empty: list[np.ndarray]) -> tuple[np.ndarray | None, Any]:
    """What stands on a square drawn with more than flat ground: where it differs from the nearest of the board's empty
    squares, as a filled silhouette; and the colour of its outer ring, where a piece with something drawn on it still
    shows its own side's colour. None where nothing does."""
    from scipy import ndimage

    pixels = square[..., :3].astype(np.float32)
    alike = [e for e in empty if e.shape == pixels.shape]
    if not alike:
        return _silhouette(square), None
    nearest = min(alike, key=lambda e: float(np.abs(pixels - e).mean()))
    unlike = np.abs(pixels - nearest).max(axis=2) > UNLIKE_GROUND
    filled = ndimage.binary_fill_holes(unlike)
    labels, count = ndimage.label(filled)
    if not count:
        return None, None
    sizes = ndimage.sum(filled, labels, index=np.arange(1, count + 1))
    largest = labels == (1 + int(np.argmax(sizes)))
    if largest.sum() < A_PIECE_COVERS * largest.size:
        return None, None
    ring = largest & ~ndimage.binary_erosion(largest, iterations=max(1, min(largest.shape) // 12))
    edge = ring if ring.any() else largest
    return largest, np.median(pixels[edge], axis=0)


def _spilled_from_below(silhouettes: dict[tuple[int, int], np.ndarray]) -> set[tuple[int, int]]:
    """Squares whose silhouette is the top of a piece standing on the square below, drawn taller than its square: it
    runs off its own square's bottom edge where the one below runs off its top edge. LIVE 11 October 2026 a figure
    standing on a piece of each side reached up into the square above and was read as a piece there."""
    spilled = set()
    for (row, column), above in silhouettes.items():
        below = silhouettes.get((row + 1, column))
        if below is None or above.shape[1] != below.shape[1]:
            continue
        joined = above[-1, :] & below[0, :]
        if joined.sum() >= max(2, above.shape[1] // 10):
            spilled.add((row, column))
    return spilled


def _two_colours(colours: list[np.ndarray]) -> list[list[float]]:
    """The two colours a set of colours falls into: begun by cutting them at their middle along the way they vary
    most, each side then the middle of the colours nearer it. Middles, not means, and not the two furthest apart: one
    piece drawn with another colour on it (a figure standing on a chip) does not move a side."""
    if len(colours) < 2:
        return [list(map(float, colours[0]))] if colours else []
    stacked = np.stack(colours)
    centred = stacked - np.median(stacked, axis=0)
    _u, _s, axes = np.linalg.svd(centred, full_matrices=False)
    along = centred @ axes[0]
    cut = float(np.median(along))
    low, high = stacked[along <= cut], stacked[along > cut]
    if not len(low) or not len(high):
        return [list(map(float, np.median(stacked, axis=0)))]
    centres = np.stack([np.median(low, axis=0), np.median(high, axis=0)])
    for _ in range(20):
        nearer = np.argmin(np.linalg.norm(stacked[:, None, :] - centres[None, :, :], axis=2), axis=1)
        moved = np.stack([np.median(stacked[nearer == k], axis=0) if (nearer == k).any() else centres[k] for k in (0, 1)])
        if np.allclose(moved, centres):
            break
        centres = moved
    return [list(map(float, c)) for c in centres]


def _look(silhouette: np.ndarray, square: np.ndarray | None = None) -> np.ndarray:
    """A piece's look: its outline filled, and beside it the lines drawn inside it. Pieces that share an outline and
    differ only in what is drawn on them (a mark, a letter, a hole) are told apart by the second; the lines are where
    brightness changes sharply, whichever way, so a light piece and a dark piece of one kind draw them alike."""
    from PIL import Image
    from scipy import ndimage

    outline = Image.fromarray(silhouette.astype(np.uint8) * 255).resize((LOOK_SIDE, LOOK_SIDE), Image.BILINEAR)
    outline_look = np.asarray(outline, dtype=np.float32) / 255.0
    inner = np.zeros_like(outline_look)
    if square is not None:
        # At the look's own scale, so a board drawn small and one drawn large give the same lines.
        grey = Image.fromarray(square[..., :3].astype(np.uint8)).convert("L").resize((LOOK_SIDE, LOOK_SIDE),
                                                                                      Image.BILINEAR)
        grey_look = np.asarray(grey, dtype=np.float32)
        sharp = np.hypot(ndimage.sobel(grey_look, axis=0), ndimage.sobel(grey_look, axis=1))
        inside = ndimage.binary_erosion(outline_look > 0.5, iterations=2)
        if inside.any():
            scale = float(np.percentile(sharp[inside], 90)) or 1.0
            inner = np.where(inside, np.clip(sharp / scale, 0.0, 1.0), 0.0).astype(np.float32)
    return np.concatenate([outline_look, inner], axis=0)


def _apart(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.abs(one - other).mean())


def _widest_gap(looks: list[np.ndarray]) -> float:
    """The cut between alike and unlike, from the steps of the tree that joins every look to its nearest (a
    single-linkage tree). Steps of exactly nothing are pieces drawn identically. Among the rest, one jump that dwarfs
    every other splits noise from kinds; where none does, the rest are all differences between kinds if any pieces were
    drawn identically, and all noise of one kind if none were."""
    count = len(looks)
    if count < 2:
        return 0.0
    apart = np.array([[_apart(a, b) for b in looks] for a in looks])
    joined, steps = {0}, []
    nearest = apart[0].copy()
    while len(joined) < count:
        length, nxt = min((nearest[j], j) for j in range(count) if j not in joined)
        steps.append(float(length))
        joined.add(nxt)
        nearest = np.minimum(nearest, apart[nxt])
    steps.sort()
    # Below one cell of the look wholly different, a difference is under what a look can tell: kept at that, so a
    # look a ten-thousandth off is not a jump of three from one a thirty-thousandth off.
    least = 1.0 / looks[0].size
    some = [max(step, least) for step in steps if step > 1e-9]
    identical = len(some) < len(steps)
    if len(some) >= 2:
        # Two groups where one jump, as a ratio, dwarfs every other: more than twice the next widest, in log terms.
        # LIVE 20 November 2026 on En Croissant at its own size the jump from noise to kinds was 2.36 times and the
        # next widest 1.30; among the kinds of a board drawn the same way every time, no jump stands alone like that.
        jumps = sorted(((float(np.log(some[i + 1] / some[i])), i) for i in range(len(some) - 1)), reverse=True)
        widest, at = jumps[0]
        next_widest = jumps[1][0] if len(jumps) > 1 else 0.0
        if widest > 2.0 * next_widest:
            return float(np.sqrt(some[at] * some[at + 1]))
    if some and identical:
        return some[0] / 2.0
    return (some[-1] if some else 0.0) * 2.0 + 1e-9


@dataclass
class PiecesSeen:
    """The board read: ``cells[row][column]`` is None for an empty square, else (side, look): side 0 is the lighter
    side, look an index into ``Looks.kinds``, or None for a piece whose look is like none of them on a board read as
    settled. ``nearest`` holds, for each of those, the kind it looks most like."""

    lattice: Lattice
    cells: list[list[tuple[int, int | None] | None]]
    nearest: dict[tuple[int, int], int] = field(default_factory=dict)

    def says(self) -> str:
        return "\n".join(" ".join("." if cell is None else f"{'ab'[cell[0]]}{'?' if cell[1] is None else cell[1]}"
                                   for cell in row) for row in self.cells)

    def occupied(self) -> list[tuple[int, int]]:
        return [(r, c) for r, row in enumerate(self.cells) for c, cell in enumerate(row) if cell is not None]


@dataclass
class Looks:
    """The looks of the pieces of one board, kept from one picture to the next: each kind's silhouette, the cut between
    alike and unlike, and the colours of the two sides."""

    kinds: list[np.ndarray] = field(default_factory=list)
    cut: float = 0.0
    sides: list[float] = field(default_factory=list)
    #: A board's own empty squares, where they are drawn with more than flat ground: what stands on a square is what
    #: differs from the nearest of them, and a piece's side is the colour of its outer ring, as three colours.
    empty: list[np.ndarray] = field(default_factory=list)
    side_colours: list[list[float]] = field(default_factory=list)
    #: Looks whose colour read as the other side where they stood at a game's start: their side is the one they began
    #: on, whatever their colour says.
    side_of_kind: dict[int, int] = field(default_factory=dict)
    #: Looks that are another drawing of a kind kept under another look's name, each with that kind's name: read, they
    #: are that kind. One kind can show two outlines on one board, one in each side's colour against the empty square,
    #: and a look learned of each is two looks of one kind.
    drawn_also: dict[int, int] = field(default_factory=dict)
    #: While the looks are being learned again: the looks kept before, and the cut they were told apart by, so each
    #: look learned again takes the name of the one it is alike with.
    before: list[np.ndarray] = field(default_factory=list, repr=False)
    cut_before: float = field(default=0.0, repr=False)

    def is_the_kind(self, look: int, kind: int) -> None:
        """The look named ``look`` is the kind named ``kind``: the two looks trade names, so the look read now is read
        under the name everything learned of that kind is kept under, and the look the kind had is kept under the other.
        No name moves but these two."""
        if not (0 <= look < len(self.kinds) and 0 <= kind < len(self.kinds)) or look == kind:
            return
        self.kinds[look], self.kinds[kind] = self.kinds[kind], self.kinds[look]
        sides = {kind: self.side_of_kind[look]} if look in self.side_of_kind else {}
        sides.update({look: self.side_of_kind[kind]} if kind in self.side_of_kind else {})
        self.side_of_kind = {k: v for k, v in self.side_of_kind.items() if k not in (look, kind)} | sides
        traded = {look: kind, kind: look}
        drawn = {traded.get(one, one): traded.get(was, was) for one, was in self.drawn_also.items()}
        self.drawn_also = {one: was for one, was in drawn.items() if one != was}

    def also_drawn_as(self, look: int, kind: int) -> None:
        """The look named ``look`` is another drawing of the kind named ``kind``: read, it is that kind, and so is every
        look that was read as ``look``. Its own look is kept, so each drawing is still told apart from the rest."""
        if not (0 <= look < len(self.kinds) and 0 <= kind < len(self.kinds)):
            return
        kind = self.drawn_also.get(kind, kind)
        if look == kind:
            return
        self.drawn_also = {one: (kind if was == look else was) for one, was in self.drawn_also.items()} | {look: kind}

    def _drawn(self, look: int | None) -> int | None:
        """The kind a look is read as: its own name, or the kind it is another drawing of."""
        return look if look is None else self.drawn_also.get(look, look)

    def as_memory(self) -> dict:
        """The looks she knows on this board, kept with what she learned of the game, so the next sitting calls each
        kind by the same name. Each look is kept whole, as one string of bytes: kept as rows of numbers, a record too
        big to keep lost the oldest rows of each, and a look cut in half is no look (LIVE 20 November 2026). Each is
        packed: unpacked, eleven looks were a third of the record En Croissant's board is kept in, and the record over
        its bound lost its first five looks (LIVE 5 December 2026)."""
        import base64
        import zlib

        return {"kinds": [_PACKED + base64.b64encode(zlib.compress(
                              np.round(np.clip(kind, 0.0, 1.0) * 255).astype(np.uint8).tobytes(), 9)).decode("ascii")
                          for kind in self.kinds],
                "cut": self.cut, "sides": list(self.sides),
                "empty": [{"shape": list(e.shape), "pixels": base64.b64encode(np.clip(e, 0, 255).astype(np.uint8)
                                                                               .tobytes()).decode("ascii")}
                          for e in self.empty],
                "side_colours": [list(c) for c in self.side_colours],
                "side_of_kind": {str(k): int(v) for k, v in self.side_of_kind.items()},
                "drawn_also": {str(k): int(v) for k, v in self.drawn_also.items()}}

    @classmethod
    def from_memory(cls, kept: dict) -> Looks:
        """The looks kept, where they are looks as they are taken now; nothing where they were taken another way."""
        import base64
        import binascii
        import zlib

        try:
            kinds = []
            for kind in kept.get("kinds", []):
                if isinstance(kind, str):
                    packed = kind.startswith(_PACKED)
                    raw = base64.b64decode(kind.removeprefix(_PACKED))
                    raw = np.frombuffer(zlib.decompress(raw) if packed else raw, dtype=np.uint8)
                    if raw.size != 2 * LOOK_SIDE * LOOK_SIDE:
                        return cls()
                    kinds.append(raw.reshape(2 * LOOK_SIDE, LOOK_SIDE).astype(np.float32) / 255.0)
                else:
                    kinds.append(np.asarray(kind, dtype=np.float32))
            if any(kind.shape != (2 * LOOK_SIDE, LOOK_SIDE) for kind in kinds):
                return cls()
            empty = [np.frombuffer(base64.b64decode(e["pixels"]), dtype=np.uint8).reshape(e["shape"]).astype(np.float32)
                     for e in kept.get("empty", [])]
            drawn = {int(k): int(v) for k, v in (kept.get("drawn_also") or {}).items()}
            return cls(kinds=kinds, cut=float(kept.get("cut", 0.0)), sides=[float(s) for s in kept.get("sides", [])],
                       empty=empty, side_colours=[[float(v) for v in c] for c in kept.get("side_colours", [])],
                       side_of_kind={int(k): int(v) for k, v in kept.get("side_of_kind", {}).items()},
                       drawn_also={k: v for k, v in drawn.items()
                                   if 0 <= k < len(kinds) and 0 <= v < len(kinds) and k != v})
        except (TypeError, ValueError, binascii.Error, zlib.error):
            return cls()

    def read(self, picture: np.ndarray, lattice: Lattice | None = None, *, settled: bool = False) -> PiecesSeen | None:
        """The board in ``picture`` read square by square; None where there is no board.

        ``settled``: the kinds are known, learned from a board at its start, and a look like none of them is read as a
        piece of that side whose kind is unread, not as a kind of its own. A game's marks (a piece picked up, a square
        it may go to, a glow) change how a piece looks while they last; learned as kinds, they part the board she sees
        from the board she holds for good. LIVE 20 November 2026 her record of En Croissant's board, with six kinds of
        piece, held sixteen."""
        picture = np.asarray(picture)
        lattice = lattice or squares_of_one_ground(picture)
        if lattice is None:
            return None
        found: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        silhouettes: dict[tuple[int, int], np.ndarray] = {}
        if self.empty:
            for row in range(lattice.rows):
                for column in range(lattice.columns):
                    square = lattice.square(picture, row, column)
                    if square.size:
                        silhouette, _colour = _against_the_empty(square, self.empty)
                        if silhouette is not None:
                            silhouettes[(row, column)] = silhouette
        spilled = _spilled_from_below(silhouettes)

        for row in range(lattice.rows):
            for column in range(lattice.columns):
                square = lattice.square(picture, row, column)
                if square.size == 0:
                    continue
                if self.empty:
                    if (row, column) not in silhouettes or (row, column) in spilled:
                        continue
                    silhouette, colour = _against_the_empty(square, self.empty)
                    if silhouette is None:
                        continue
                else:
                    silhouette = _silhouette(square)
                    if silhouette is None:
                        continue
                    colour = float(np.median(square[..., :3][silhouette].astype(np.float32)))
                found[(row, column)] = (_look(silhouette, square), colour)
        if not self.kinds and found:
            self._learn([v[0] for v in found.values()], [v[1] for v in found.values()])
            self._named_as_before()
        cells: list[list[tuple[int, int | None] | None]] = [[None] * lattice.columns for _ in range(lattice.rows)]
        nearest: dict[tuple[int, int], int] = {}
        for (row, column), (look, colour) in found.items():
            if settled and self.kinds:
                apart = [_apart(look, kind) for kind in self.kinds]
                closest = int(np.argmin(apart))
                kind: int | None = closest if apart[closest] <= self.cut else None
                if kind is None:
                    nearest[(row, column)] = self._drawn(closest)
            else:
                kind = self._kind_of(look)
            kind = self._drawn(kind)
            side = self.side_of_kind.get(kind, self._side_of(colour)) if kind is not None else self._side_of(colour)
            cells[row][column] = (side, kind)
        return PiecesSeen(lattice, cells, nearest)

    def the_empty_squares_are(self, picture: np.ndarray, lattice: Lattice, rows: tuple[int, ...]) -> None:
        """The squares of ``rows`` hold nothing: what they look like is what this board's empty squares look like, one
        image for each look among them. Everything learned of the looks before is learned again, from what differs
        from them."""
        picture = np.asarray(picture)
        images: list[np.ndarray] = []
        for row in rows:
            for column in range(lattice.columns):
                square = lattice.square(picture, row, column)[..., :3].astype(np.float32)
                if square.size == 0 or (images and square.shape != images[0].shape):
                    continue
                if not any(float(np.abs(square - kept).mean()) < UNLIKE_GROUND / 4 for kept in images):
                    images.append(square)
        self.empty = images
        # Each kind's name is its place among the looks, and everything learned of how the kinds move is kept under
        # those names: the looks are learned again, and each then takes the name of the one it was before.
        if self.kinds:
            self.before, self.cut_before = list(self.kinds), self.cut
        self.kinds, self.cut, self.sides, self.side_colours = [], 0.0, [], []

    def _learn(self, looks: list[np.ndarray], colours: list[Any]) -> None:
        self.cut = _widest_gap(looks)
        for look in looks:
            self._kind_of(look)
        if colours and np.ndim(colours[0]) == 1:
            self.side_colours = _two_colours([np.asarray(c, dtype=np.float32) for c in colours])
            return
        values = sorted(colours)
        gaps = [(values[i + 1] - values[i], i) for i in range(len(values) - 1)]
        if gaps:
            _gap, at = max(gaps)
            light = [v for v in values[at + 1:]]
            dark = [v for v in values[:at + 1]]
            self.sides = [float(np.median(light)), float(np.median(dark))]
        else:
            self.sides = [values[0]] if values else []

    def _named_as_before(self) -> None:
        """The looks just learned again, named as before: each takes the name of the look kept before that it is alike
        with, by the wider of the two cuts, the nearest pairs first; a name no new look took keeps its old look; and a
        look like none kept takes a name after them all. Numbered in the order a reading met them, a look met first that
        was new took the first name, and every kind after it moved up one: LIVE 1 December 2026 her record held each
        kind's ways under its old name and the board's start under the new."""
        if not self.before:
            return
        before, self.before = self.before, []
        cut = max(self.cut, self.cut_before)
        pairs = sorted((_apart(new, old), i, j) for i, new in enumerate(self.kinds) for j, old in enumerate(before))
        named: dict[int, int] = {}
        taken: set[int] = set()
        for apart, i, j in pairs:
            if apart > cut:
                break
            if i not in named and j not in taken:
                named[i] = j
                taken.add(j)
        kinds = list(before)
        for i, j in named.items():
            kinds[j] = self.kinds[i]
        kinds.extend(look for i, look in enumerate(self.kinds) if i not in named)
        logger.info("a board's pieces' looks learned again against its empty squares: %d of %d looks took the names of "
                    "looks kept before, %d were new and named after them", len(named), len(self.kinds),
                    len(self.kinds) - len(named))
        self.kinds = kinds

    def _side_of(self, colour: Any) -> int:
        if np.ndim(colour) == 1 and self.side_colours:
            return int(np.argmin([float(np.linalg.norm(np.asarray(colour) - np.asarray(c))) for c in self.side_colours]))
        if not self.sides:
            return 0
        return int(np.argmin([abs(float(colour) - s) for s in self.sides]))

    def learn_at(self, picture: np.ndarray, lattice: Lattice, row: int, column: int,
                 among: set[int] | None = None) -> int | None:
        """The look of the piece on one square taken as a kind: one she knows where it is like one, else a new one.
        For a piece the game has just changed, not for a reading of the board, where a mark is not a kind. ``among``
        is the kinds it may be, where some are known not to be its: a look like only those is a new kind."""
        square = lattice.square(np.asarray(picture), row, column)
        silhouette = _silhouette(square) if square.size else None
        if silhouette is None:
            return None
        return self._kind_of(_look(silhouette, square), among)

    def resemblance_when_named(self, kept: Looks, by_kind: dict[int, int]) -> float:
        """Mean visual disagreement for a proposed mapping from current to retained kinds."""
        return float(np.mean([_apart(self.kinds[new], kept.kinds[old]) for new, old in by_kind.items()]))

    def named_for_the_opening(self, kept: Looks, by_kind: dict[int, int]) -> Looks:
        """Bind refreshed drawings to the IDs used by the retained world model."""
        from dataclasses import replace

        kinds = list(kept.kinds)
        for current, previous in by_kind.items():
            kinds[previous] = self.kinds[current]
        return replace(self, kinds=kinds, side_of_kind={by_kind[k]: side for k, side in self.side_of_kind.items()
                                                       if k in by_kind}, drawn_also=dict(kept.drawn_also))

    def _kind_of(self, look: np.ndarray, among: set[int] | None = None) -> int:
        """The kind a look is, a new one where it is like none kept; a kind's look is kept as the first seen of it."""
        choices = [i for i in range(len(self.kinds)) if among is None or self._drawn(i) in among]
        if choices:
            apart = [_apart(look, self.kinds[i]) for i in choices]
            nearest = int(np.argmin(apart))
            if apart[nearest] <= self.cut:
                return self._drawn(choices[nearest])
        self.kinds.append(look)
        return len(self.kinds) - 1


@invariant("perception.pieces_by_their_look_widest_gap_splits_alike_from_unlike", scope="perception",
           owner="core/perception/pieces_by_their_look.py", observational=False)
def _widest_gap_invariant() -> tuple:
    """Looks drawn identically per kind, and looks that differ a little per kind, are cut between kinds."""
    blank = np.zeros((2 * LOOK_SIDE, LOOK_SIDE), np.float32)
    one, two = blank.copy(), blank.copy()
    one[4:20, 8:16] = 1.0
    two[2:22, 4:20] = 1.0
    cut = _widest_gap([one, one, two, two])
    assert 0.0 < cut < _apart(one, two)
    nudged = one.copy()
    nudged[4, 8] = 0.5
    cut = _widest_gap([one, nudged, one, two, two, two])
    assert _apart(one, nudged) < cut < _apart(one, two)
    return ()
