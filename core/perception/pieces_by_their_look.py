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
one kind is not a constant: it is the widest gap in how far apart the looks on this board are. A board drawn at whole
pixels draws a kind alike to the pixel on squares of one ground and otherwise on the other, where its smoothed rim takes
in the ground: looks told apart only by where they stand are joined, and each side's colour is read at whatever level of
its pieces' brightness parts the two ends of a board at its start.

A board is drawn in layers: its squares, then the game's marks on them (the last move, a piece under attack, a piece
picked up, where it may go), then the pieces over all of it. A mark changes the ground round a piece and leaves the
piece's own pixels as they were, so each piece's own drawing is kept from a board at its start, where nothing is marked,
and a piece is found by its drawing first: what differs from the ground takes in a mark, and the look it gives is the
mark's as much as the piece's.

Nothing here knows a game, a piece set or a colour scheme.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections.abc import Callable, Hashable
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
#: The side of the grid a piece's own drawing is kept and compared on, twice a look's: a piece's drawing holds its
#: lines as well as its outline.
DRAWING_SIDE = 2 * LOOK_SIDE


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


def _ground_varies(square: np.ndarray) -> float:
    """The furthest any pixel of a square's four corners is from its ground: how much the ground itself varies."""
    side = min(square.shape[:2])
    inset, patch = max(1, side // 30), max(2, side // 12)
    near, far = slice(inset, inset + patch), slice(-inset - patch, -inset)
    ground = _ground_of(square)
    return max(float(np.abs(square[rows, columns][..., :3].astype(np.float32) - ground).max())
               for rows in (near, far) for columns in (near, far))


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


def _whole_at_drawing_side(square: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A square's colours on the drawing's grid, and which of its cells are wholly a piece's own pixels: every pixel the
    cell covers is one ``own`` holds. A pixel at a piece's rim is part ground, whatever its ground is, so the rim is
    left out first; what is left of a piece's pixels under any mark is its own colour."""
    from PIL import Image
    from scipy import ndimage

    side = (DRAWING_SIDE, DRAWING_SIDE)
    colours = np.asarray(Image.fromarray(np.clip(square[..., :3], 0, 255).astype(np.uint8)).resize(side, Image.BOX),
                         dtype=np.float32)
    inner = ndimage.binary_erosion(own)
    covered = np.asarray(Image.fromarray(inner.astype(np.uint8) * 255).resize(side, Image.BOX), dtype=np.float32)
    return colours, covered >= 255.0


def _alike_on(colours: np.ndarray, drawing: np.ndarray, whole: np.ndarray, within: np.ndarray) -> float:
    """The share of a drawing's own cells that ``colours`` shows as the drawing has them: each no further off in any
    channel than ``within`` holds for that cell."""
    if not whole.any():
        return 0.0
    return float((np.abs(colours[whole] - drawing[whole]).max(axis=1) <= within[whole]).mean())


@dataclass(frozen=True)
class _AlikeAt:
    """The drawings stacked, drawing on drawing, with how far off each cell may be and still be its own, and the most of
    its own cells anything else shows of each (``Looks._alike_where_not``)."""

    keys: list[tuple[int, int]]
    #: Channel first: each channel of every drawing, then the next.
    drawings: np.ndarray
    whole: np.ndarray
    within: np.ndarray
    at: np.ndarray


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
    """The cut between alike and unlike (``_cut_between_kinds``)."""
    return _cut_between_kinds(looks)[0]


def _cut_between_kinds(looks: list[np.ndarray]) -> tuple[float, bool, bool]:
    """The cut between alike and unlike, from the steps of the tree that joins every look to its nearest (a
    single-linkage tree), and whether it was cut by copies. Steps of exactly nothing are pieces drawn identically. Among
    the rest, one jump that dwarfs every other splits noise from kinds; where none does, the rest are all differences
    between kinds if any pieces were drawn identically (cut by copies), and all noise of one kind if none were (and
    whether it was that: nothing found to cut by).

    Drawn identically, two pieces stood on squares of one ground: a piece drawn on another ground differs from them at
    its rim, and cut by copies it is a kind of its own (``Looks.alike_but_for_where_they_stand``)."""
    count = len(looks)
    if count < 2:
        return 0.0, False, False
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
            return float(np.sqrt(some[at] * some[at + 1])), False, False
    if some and identical:
        return some[0] / 2.0, True, False
    return (some[-1] if some else 0.0) * 2.0 + 1e-9, False, bool(some)


def _kinds_past_where_they_fall(looks: list[np.ndarray], moves: list[float]) -> tuple[list[np.ndarray], float]:
    """Kinds of looks no cut parts, and the cut between them. Each look is moved as far as where it falls on the pixels
    moves it (``moves``): two looks no further apart than the two of those together may be one piece drawn at two
    places, and looks joined that way are one kind. Each kind is kept as its look nearest all the others, in the order a
    reading met them; the cut is as far as a look of a kind was from the kept one, or as where they fall explains.

    On 42 piece sets drawn on two boards and shown at a scale that is not whole, a game's start read each kind under
    one name and no two kinds under one on 13 boards of 84 before and 63 after at 90 pixels to a square shown at
    0.8317, and on 5 before and 48 after at 128 shown at 0.47; none read right before was read wrong after, there or
    at whole scales. A start of one kind only, as draughts begins, was read as one kind on 19 boards before and 56
    after at 0.8317, and on 40 and 61 at 0.47. Two kinds whose looks differ by less than where they fall moves them
    are joined: a king and a queen of some sets, or a disc and a block drawn small with hard edges. A look moved half a
    pixel is also smoothed a little by the move, so what placement explains is somewhat overstated."""
    count = len(looks)
    apart = np.array([[_apart(a, b) for b in looks] for a in looks])
    parent = list(range(count))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(count):
        for j in range(i + 1, count):
            if apart[i, j] <= moves[i] + moves[j]:
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    kept_of = {at: min(members, key=lambda m: float(apart[m, members].max())) for at, members in groups.items()}
    kept = list(kept_of.values())
    cut = max(max(float(apart[i, kept_of[root(i)]]), moves[i] + moves[kept_of[root(i)]]) for i in range(count))
    return [looks[k] for k in kept], cut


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
    #: Each piece's own drawing, by side and kind, from a board at its start: its colours on the drawing's grid, and the
    #: cells wholly its own. A piece is found by it under whatever mark the game draws below it.
    drawings: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)
    #: For each drawing, how far off each of its cells may be and still be its own: nearer its colour than any ground
    #: of the board; and the most of its own cells any other drawing, or a square's bare ground, shows so. A square
    #: that shows more of them than that shows that drawing. Worked out again when the drawings change, and kept
    #: stacked, drawing on drawing, so a square is held against all of them at once.
    _alike_at: _AlikeAt | None = field(default=None, repr=False, compare=False)
    #: Whether the looks just learned were told apart by pieces drawn identically, so that every look unlike another
    #: was taken for a kind of its own, until they are joined where only where they stand tells them apart.
    cut_by_copies: bool = field(default=False, repr=False, compare=False)
    #: How far through the brightness of a piece's pixels its colour is read, in hundredths: the middle, unless the two
    #: sides of a board at its start were parted at another (``sides_told_by_where_they_began``).
    side_level: float = 50.0

    def is_the_kind(self, look: int, kind: int) -> None:
        """The look named ``look`` is the kind named ``kind``: the two looks trade names, so the look read now is read
        under the name everything learned of that kind is kept under, and the look the kind had is kept under the other.
        No name moves but these two."""
        if not (0 <= look < len(self.kinds) and 0 <= kind < len(self.kinds)) or look == kind:
            return
        self.kinds[look], self.kinds[kind] = self.kinds[kind], self.kinds[look]
        swapped = {look: kind, kind: look}
        self.drawings = {(side, swapped.get(k, k)): drawn for (side, k), drawn in self.drawings.items()}
        self._alike_at = None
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
                "cut": self.cut, "sides": list(self.sides), "side_level": self.side_level,
                "empty": [{"shape": list(e.shape), "pixels": base64.b64encode(np.clip(e, 0, 255).astype(np.uint8)
                                                                               .tobytes()).decode("ascii")}
                          for e in self.empty],
                "side_colours": [list(c) for c in self.side_colours],
                "side_of_kind": {str(k): int(v) for k, v in self.side_of_kind.items()},
                "drawn_also": {str(k): int(v) for k, v in self.drawn_also.items()},
                "drawings": [{"side": side, "kind": kind, "of": DRAWING_SIDE,
                              "colours": _PACKED + base64.b64encode(zlib.compress(
                                  np.clip(colours, 0, 255).astype(np.uint8).tobytes(), 9)).decode("ascii"),
                              "whole": _PACKED + base64.b64encode(zlib.compress(
                                  np.packbits(whole).tobytes(), 9)).decode("ascii")}
                             for (side, kind), (colours, whole) in sorted(self.drawings.items())]}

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
            looks = cls(kinds=kinds, cut=float(kept.get("cut", 0.0)), sides=[float(s) for s in kept.get("sides", [])],
                        side_level=min(100.0, max(0.0, float(kept.get("side_level", 50.0)))),
                        empty=empty, side_colours=[[float(v) for v in c] for c in kept.get("side_colours", [])],
                        side_of_kind={int(k): int(v) for k, v in kept.get("side_of_kind", {}).items()},
                        drawn_also={k: v for k, v in drawn.items()
                                    if 0 <= k < len(kinds) and 0 <= v < len(kinds) and k != v})
        except (TypeError, ValueError, binascii.Error, zlib.error):
            return cls()
        # Drawings kept another way, or of kinds no longer kept, are left out; the looks are kept whatever they hold.
        for drawn in kept.get("drawings") or []:
            try:
                if int(drawn["of"]) != DRAWING_SIDE or not 0 <= int(drawn["kind"]) < len(kinds):
                    continue
                cells = DRAWING_SIDE * DRAWING_SIDE
                colours = np.frombuffer(zlib.decompress(base64.b64decode(drawn["colours"].removeprefix(_PACKED))),
                                        dtype=np.uint8)
                whole = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
                    drawn["whole"].removeprefix(_PACKED))), dtype=np.uint8))[:cells]
                if colours.size != 3 * cells or whole.size != cells:
                    continue
                looks.drawings[(int(drawn["side"]), int(drawn["kind"]))] = (
                    colours.reshape(DRAWING_SIDE, DRAWING_SIDE, 3).astype(np.float32),
                    whole.reshape(DRAWING_SIDE, DRAWING_SIDE).astype(bool))
            except (KeyError, TypeError, ValueError, binascii.Error, zlib.error):
                continue
        return looks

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
        shown: dict[tuple[int, int], np.ndarray] = {}
        learning_from: dict[tuple[int, int], np.ndarray] = {}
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
                    colour = float(np.percentile(square[..., :3][silhouette].astype(np.float32), self.side_level))
                found[(row, column)] = (_look(silhouette, square), colour)
                if self.drawings:
                    shown[(row, column)] = square
                if not self.kinds:
                    learning_from[(row, column)] = square
        drawn = dict(zip(shown, self._drawn_in(list(shown.values()))))
        if not self.kinds and found:
            self._learn([v[0] for v in found.values()], [v[1] for v in found.values()],
                        [learning_from[at] for at in found])
            self._named_as_before()
        cells: list[list[tuple[int, int | None] | None]] = [[None] * lattice.columns for _ in range(lattice.rows)]
        nearest: dict[tuple[int, int], int] = {}
        for (row, column), (look, colour) in found.items():
            if drawn.get((row, column)) is not None:
                # A piece's own drawing found where it stands: it is that piece, under whatever the game drew there.
                side, kind = drawn[(row, column)]
                cells[row][column] = (side, self._drawn(kind))
                continue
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
        # Each drawing was told from the ground it was learned on: learned again with the looks.
        self.drawings, self._alike_at = {}, None

    def _learn(self, looks: list[np.ndarray], colours: list[Any], squares: list[np.ndarray] | None = None) -> None:
        self.cut, self.cut_by_copies, nothing_to_cut_by = _cut_between_kinds(looks)
        if squares is not None and nothing_to_cut_by:
            # The cut found nothing to cut by and took every look for one kind: each look is moved as far as where it
            # falls on the pixels can move it, and looks further apart than that are told apart.
            self.kinds, self.cut = _kinds_past_where_they_fall(looks, [self._placement_moves(sq) for sq in squares])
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

    def _look_of(self, square: np.ndarray) -> np.ndarray | None:
        """A square's look as a reading makes it, or None where nothing stands on it."""
        silhouette = _against_the_empty(square, self.empty)[0] if self.empty else _silhouette(square)
        return None if silhouette is None else _look(silhouette, square)

    def _placement_moves(self, square: np.ndarray) -> float:
        """How far a piece's look moves when it is drawn half a pixel over, any way. Two pieces of one kind on squares
        that fall differently on the pixels are each at most half a pixel from the place between them, so they differ
        by at most the sum of how far each moves."""
        from scipy import ndimage

        here = self._look_of(square)
        if here is None:
            return 0.0
        pixels = square.astype(np.float32)
        most = 0.0
        for across, down in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            shift = (down / 2.0, across / 2.0) + (0.0,) * (pixels.ndim - 2)
            moved = np.clip(ndimage.shift(pixels, shift, order=1, mode="nearest"), 0, 255).astype(square.dtype)
            there = self._look_of(moved)
            if there is not None:
                most = max(most, _apart(here, there))
        return most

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
        also = dict(kept.drawn_also)
        for current, previous in by_kind.items():
            kinds[previous] = self.kinds[current]
        # A kind drawn otherwise where it stands elsewhere (``alike_but_for_where_they_stand``) keeps each drawing.
        for look, kind in self.drawn_also.items():
            if kind in by_kind and look not in by_kind:
                also[len(kinds)] = by_kind[kind]
                kinds.append(self.kinds[look])
        return replace(self, kinds=kinds, side_of_kind={by_kind[k]: side for k, side in self.side_of_kind.items()
                                                       if k in by_kind}, drawn_also=also,
                       drawings={(side, by_kind[k]): drawn for (side, k), drawn in self.drawings.items()
                                 if k in by_kind}, _alike_at=None)

    def _own_pixels(self, square: np.ndarray) -> np.ndarray:
        """The pixels a piece draws on its square: those off its flat ground by more than one level, as flat ground
        never is; or unlike the nearest of the board's empty squares where they are drawn with more than flat ground.
        Off by less than a piece must be to be told from ground while the ground is unknown, a light piece's fill on a
        light square is still its own: drawn where nothing is marked, the ground is known.

        What a piece's lines enclose is its own wherever it is off its ground by more than the ground itself varies: a
        hole the ground shows through is off by no more. LIVE 21 December 2026 a queen's fill was six levels off the
        one square she began on. Her drawing was kept as her outline, 115 cells where a king had 730, and once she
        moved she was read as a bishop: two games lost the board at the same move."""
        alike = [e for e in self.empty if e.shape == square[..., :3].shape]
        if not alike:
            from scipy import ndimage

            off = np.abs(square[..., :3].astype(np.float32) - _ground_of(square)).max(axis=2)
            lines = off > (1 << LEVELS_SHIFT)
            return lines | (ndimage.binary_fill_holes(lines) & (off > _ground_varies(square)))
        pixels = square[..., :3].astype(np.float32)
        nearest = min(alike, key=lambda e: float(np.abs(pixels - e).mean()))
        return np.abs(pixels - nearest).max(axis=2) > UNLIKE_GROUND

    def sides_told_by_where_they_began(self, picture: np.ndarray, lattice: Lattice, seen: PiecesSeen,
                                       end: Callable[[int, int], bool]) -> bool:
        """At a game's start each side stands at its own ``end``: where the sides she reads do not hold one end each,
        the level of her pieces' brightness that parts the two ends widest is the one their colours are read at from
        then on, and each side's colour is its own edge of that gap, so a piece is the side whose edge it is nearer.
        Whether it changed.

        A piece drawn with a thick dark outline and a light fill is mostly outline: the middle of its brightness is
        dark, and a light side's piece read by it is the dark side's. And where the middle of each piece's brightness
        does part the ends, the middles of the two sides may not: a light piece darker than most of its side was nearer
        the dark side's middle. Of 42 piece sets drawn as a browser draws them, each on two boards, 13 boards were read
        at their start with pieces of both sides at each end, and were no game to her; 26, once kinds were joined
        across the two ends (``alike_but_for_where_they_stand``); and none, with sides told this way."""
        if self.side_colours:
            return False
        picture = np.asarray(picture)
        pixels: dict[bool, list[np.ndarray]] = {True: [], False: []}
        for row, column in seen.occupied():
            square = lattice.square(picture, row, column)
            silhouette = _silhouette(square) if square.size and not self.empty else None
            if silhouette is None:
                continue
            pixels[end(row, column)].append(square[..., :3][silhouette].astype(np.float32).ravel())
        if not pixels[True] or not pixels[False]:
            return False
        read = {at_end: {self._side_of(float(np.percentile(each, self.side_level))) for each in some}
                for at_end, some in pixels.items()}
        if len(read[True]) == len(read[False]) == 1 and read[True] != read[False]:
            return False
        levels = np.arange(1, 100, dtype=np.float64)
        at = {at_end: np.stack([np.percentile(each, levels) for each in some]) for at_end, some in pixels.items()}

        def gap(level: int) -> tuple[float, float]:
            """The two edges of the gap between the ends at a level, lighter first; the lighter below where none is."""
            one, other = at[True][:, level], at[False][:, level]
            return max((float(one.min()), float(other.max())), (float(other.min()), float(one.max())),
                       key=lambda edges: edges[0] - edges[1])

        best = max(range(len(levels)), key=lambda level: gap(level)[0] - gap(level)[1])
        light, dark = gap(best)
        if light <= dark:
            return False
        self.side_level, self.sides = float(levels[best]), [light, dark]
        logger.info("the two sides of a board at its start parted at %d hundredths of their pieces' brightness, "
                    "between %.0f and %.0f", levels[best], dark, light)
        return True

    def alike_but_for_where_they_stand(self, picture: np.ndarray, lattice: Lattice, seen: PiecesSeen,
                                       place: Callable[[int, int], Hashable]) -> bool:
        """Looks told apart only by where they stand, joined as one kind each: whether any were.

        Cut by copies (``_cut_between_kinds``), every look unlike another was taken for a kind of its own. Two pieces
        drawn alike to the pixel stood alike: on one ground, and in one ``place`` of the board's (at a game's start, the
        end of it each side began at). Where pieces stand alike, two looks that differ are two kinds, and the least two
        such differ by is the least that tells kinds apart here. A look never seen standing where another is seen may
        be that other drawn on another ground or for the other side: the nearest two are joined first, while they
        differ by less than that least, and never so that one kind holds two looks seen standing alike.

        Measured on 42 piece sets drawn on two boards at whole pixels: a start read with each kind under one name and no
        two kinds under one went from 16 of 84 to 47, and to 73 with each side's colour told by where it began
        (``sides_told_by_where_they_began``). Where two kinds that never stand alike at a start differ by less than any
        two that do (a king and a queen, in 5 of the 84), they are joined, and that is not yet told apart."""
        if not self.cut_by_copies:
            return False
        self.cut_by_copies = False
        picture = np.asarray(picture)
        stands: dict[int, set[tuple[Any, Hashable]]] = {}
        for row, column in seen.occupied():
            kind = seen.cells[row][column][1]
            square = lattice.square(picture, row, column)
            if kind is None or square.size == 0:
                continue
            ground = tuple(int(v) >> LEVELS_SHIFT for v in _ground_of(square))
            stands.setdefault(kind, set()).add((ground, place(row, column)))
        names = sorted(stands)
        drawn = {name: [i for i in range(len(self.kinds)) if self._drawn(i) == name] for name in names}

        def apart(one: int, other: int) -> float:
            return min(_apart(self.kinds[a], self.kinds[b]) for a in drawn[one] for b in drawn[other])

        pairs = [(apart(a, b), a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        least = min((d for d, a, b in pairs if stands[a] & stands[b]), default=None)
        if least is None:
            return False
        group = {name: name for name in names}
        held = {name: set(stands[name]) for name in names}
        for d, a, b in sorted(pair for pair in pairs if not stands[pair[1]] & stands[pair[2]]):
            if d >= least:
                break
            one, other = group[a], group[b]
            if one == other or held[one] & held[other]:
                continue
            kept, gone = min(one, other), max(one, other)
            group = {name: kept if was == gone else was for name, was in group.items()}
            held[kept] |= held.pop(gone)
        joined = {name: was for name, was in group.items() if name != was}
        for name, was in joined.items():
            self.also_drawn_as(name, was)
        if joined:
            logger.info("looks told apart only by where they stand, as one kind each: %d looks read as %d kinds",
                        len(names), len(names) - len(joined))
        return bool(joined)

    def learn_drawings(self, picture: np.ndarray, lattice: Lattice, seen: PiecesSeen) -> None:
        """Each piece's own drawing, from a board where nothing is marked, as at a game's start: for each side and kind
        read there, its colours, and the cells that are wholly its own in every one of them standing on one ground.
        Every piece of a kind is drawn alike, each a little differently on the pixel grid; the cells all of them hold
        wholly are the ones any of them holds under a mark. A piece shows less of itself on a ground near its own
        colour (a light piece on a light square shows its lines and little else), so a drawing is taken from the
        pieces on the ground it shows most of itself against."""
        picture = np.asarray(picture)
        taken: dict[tuple[int, int], dict[tuple[int, ...], list[tuple[np.ndarray, np.ndarray]]]] = {}
        for row, column in seen.occupied():
            side, kind = seen.cells[row][column]
            square = lattice.square(picture, row, column)
            if kind is None or square.size == 0:
                continue
            ground = tuple(int(v) >> LEVELS_SHIFT for v in _ground_of(square))
            taken.setdefault((side, kind), {}).setdefault(ground, []).append(
                _whole_at_drawing_side(square, self._own_pixels(square)))
        for key, by_ground in taken.items():
            each = max(by_ground.values(), key=lambda some: np.mean([w.sum() for _c, w in some]))
            whole = np.logical_and.reduce([w for _c, w in each])
            if whole.any():
                self.drawings[key] = (np.median(np.stack([c for c, _w in each]), axis=0), whole)
        self._alike_at = None
        if taken:
            logger.info("the pieces' own drawings kept from a board where nothing is marked: %d", len(self.drawings))

    def _alike_where_not(self) -> _AlikeAt:
        """For each drawing, how far off each cell may be, and the most of its own cells another drawing, or a bare
        square of any ground, shows within that. A drawing is only told from the others by more than that.

        A cell is the piece's where it is nearer the piece's colour there than any ground the board has: halfway to the
        nearest ground, and never further than a piece's pixels are from ground at all. A light piece on a light board
        differs from the ground by less than that, and a bare square would show the piece's fill as its own."""
        if self._alike_at is None:
            # The ground round each drawing, as a square of it bare: a square with nothing on it is no piece.
            grounds = {tuple(int(v) >> LEVELS_SHIFT for v in np.median(colours[~whole], axis=0)):
                       np.median(colours[~whole], axis=0)
                       for colours, whole in self.drawings.values() if (~whole).any()}
            bare = [np.broadcast_to(ground, (DRAWING_SIDE, DRAWING_SIDE, 3)) for ground in grounds.values()]
            keys, withins, ats = list(self.drawings), [], []
            for key in keys:
                colours, whole = self.drawings[key]
                within = np.full(whole.shape, float(UNLIKE_GROUND))
                for ground in grounds.values():
                    within = np.minimum(within, np.abs(colours - ground).max(axis=2) / 2.0)
                others = [c for k, (c, _w) in self.drawings.items() if k != key] + bare
                withins.append(within)
                ats.append(max((_alike_on(other, colours, whole, within) for other in others), default=0.0))
            self._alike_at = _AlikeAt(keys, np.ascontiguousarray(np.stack([self.drawings[k][0] for k in keys])
                                                                 .transpose(3, 0, 1, 2)),
                                      np.stack([self.drawings[k][1] for k in keys]), np.stack(withins), np.array(ats))
        return self._alike_at

    def _drawn_in(self, squares: list[np.ndarray]) -> list[tuple[int, int] | None]:
        """For each square, the side and kind whose own drawing explains the most of it: the most of its own cells shown
        as it has them, less those that are not; and shown past what any other drawing or bare ground shows of it.
        Every square is held against every drawing at once: one by one, this was half of each look at the board.

        A small drawing may lie wholly inside a larger one of its colour, and a square holding the larger then shows
        the smaller too, at just what the larger drawing shows of it. LIVE 17 December 2026, a level game 43 moves
        in, a rook on h2 showed 0.789 of its own drawing and 0.800 of a pawn's, whose bar was 0.798: judged by the share
        past each bar it was a pawn, she did not see her king attacked, and four moves she sent were refused. What the
        rook shows beyond a pawn is what a pawn leaves unexplained. A piece falls a part of a pixel off from one square
        to another, so a drawing that explains a square best and falls short of its bar is laid a cell to each side.
        MEASURED that day on 4,374 squares, nine of the game's pieces on six grounds up to a pixel off: 98 read as another
        kind by the share past the bar, 342 with the drawings also moved, none so; left unread, 1,628, 338 and 573."""
        if not self.drawings or not squares:
            return [None] * len(squares)
        from PIL import Image

        side = (DRAWING_SIDE, DRAWING_SIDE)
        shown = np.stack([np.asarray(Image.fromarray(np.clip(square[..., :3], 0, 255).astype(np.uint8))
                                     .resize(side, Image.BOX), dtype=np.float32) for square in squares])
        alike = self._alike_where_not()
        cells = alike.whole.sum(axis=(1, 2))

        def shows(planes: np.ndarray) -> np.ndarray:
            # Channel by channel: a maximum across a last axis of three is many times slower than across whole planes.
            off = np.abs(planes[0][:, None] - alike.drawings[0][None])
            for channel in (1, 2):
                np.maximum(off, np.abs(planes[channel][:, None] - alike.drawings[channel][None]), out=off)
            return ((off <= alike.within[None]) & alike.whole[None]).sum(axis=(2, 3))

        def explained(held: np.ndarray) -> list[int | None]:
            best = (2 * held - cells[None]).argmax(axis=1)
            return [int(b) if cells[b] and held[n, b] / cells[b] > alike.at[b] else None for n, b in enumerate(best)]

        planes = np.ascontiguousarray(shown.transpose(3, 0, 1, 2))
        held = shows(planes)
        found = explained(held)
        short = [n for n, b in enumerate(found) if b is None]
        if short:
            most = held[short]
            for down, across in ((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x):
                np.maximum(most, shows(np.roll(planes[:, short], (down, across), axis=(2, 3))), out=most)
            for n, b in zip(short, explained(most), strict=True):
                found[n] = b
        return [None if b is None else alike.keys[b] for b in found]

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
