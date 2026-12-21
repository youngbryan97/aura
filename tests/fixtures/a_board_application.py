"""A board application for tests, with rules she is never told: it draws its board, marks the squares a picked-up piece
may go to, tints the last move, refuses moves its rules do not allow, and answers with moves of its own.

It stands in for an application on her screen (core/skills/screen_pursuit_board_of_pieces.py hands her the real one's
pixels and clicks). Its pieces are drawn as plain shapes, shuffled per run, so nothing about how a piece looks says how
it moves.
"""
from __future__ import annotations

import asyncio
import math
import random

import numpy as np
from PIL import Image, ImageDraw

from core.agency.pieces_by_their_kind import (
    FIRST,
    SECOND,
    Family,
    Move,
    Position,
    after,
    in_check,
    moves,
    outcome,
)
from core.agency.searching_by_kind import search

SHAPES = ("circle", "triangle", "square", "diamond", "cross", "star", "bar", "ring")
LIGHT, DARK = (235, 236, 239), (139, 146, 155)
LAST_LIGHT, LAST_DARK = (205, 210, 120), (170, 175, 95)
PICKED = (120, 170, 120)
#: The glow drawn below a piece that must be kept safe while it is attacked: red at its middle, gone by its corners, as
#: chessground draws it (lichess-org/chessground, assets/chessground.base.css, "square.check").
GLOW = ((0.0, (255, 0, 0, 1.0)), (0.25, (231, 0, 0, 1.0)), (0.89, (169, 0, 0, 0.0)), (1.0, (158, 0, 0, 0.0)))


def _glow_below(image: Image.Image, x0: int, y0: int, size: int) -> None:
    """The glow laid over one square's ground, before its piece is drawn."""
    y, x = np.mgrid[0:size, 0:size] + 0.5
    reach = np.hypot(x - size / 2, y - size / 2) / (size / 2 * math.sqrt(2))
    colour, alpha = np.zeros((size, size, 3)), np.zeros((size, size, 1))
    for (t0, c0), (t1, c1) in zip(GLOW, GLOW[1:]):
        inside = (reach >= t0) & (reach <= t1)
        f = np.clip((reach - t0) / (t1 - t0), 0, 1)[..., None]
        mixed = np.array(c0) * (1 - f) + np.array(c1) * f
        colour[inside], alpha[inside] = mixed[inside][:, :3], mixed[inside][:, 3:]
    ground = np.asarray(image.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float64)
    image.paste(Image.fromarray(np.round(ground * (1 - alpha) + colour * alpha).astype(np.uint8)), (x0, y0))


def _smoothly(image: Image.Image, shape: str, x0: int, y0: int, size: int, fill: tuple) -> None:
    """A piece drawn over one square at four times its size on that square's own ground, and brought down to it by the
    mean of each four by four: its rim takes in the ground it stands on."""
    times = 4
    ground = image.crop((x0, y0, x0 + size, y0 + size)).resize((size * times, size * times), Image.NEAREST)
    _shape(ImageDraw.Draw(ground), shape, size * times / 2, size * times / 2, size * 0.34 * times, fill, (20, 20, 20),
           line=times)
    image.paste(ground.resize((size, size), Image.BOX), (x0, y0))


def _shape(draw: ImageDraw.ImageDraw, shape: str, x: float, y: float, s: float, fill: tuple, out: tuple,
           line: int = 1) -> None:
    """One piece's shape, its outline ``line`` times as wide as the board draws it."""
    if shape == "circle":
        draw.ellipse([x - s, y - s, x + s, y + s], fill=fill, outline=out, width=3 * line)
    elif shape == "triangle":
        draw.polygon([(x, y - s), (x - s, y + s), (x + s, y + s)], fill=fill, outline=out, width=line)
    elif shape == "square":
        draw.rectangle([x - s * 0.8, y - s * 0.8, x + s * 0.8, y + s * 0.8], fill=fill, outline=out, width=3 * line)
    elif shape == "diamond":
        draw.polygon([(x, y - s), (x + s, y), (x, y + s), (x - s, y)], fill=fill, outline=out, width=line)
    elif shape == "cross":
        t = s / 3
        draw.polygon([(x - t, y - s), (x + t, y - s), (x + t, y - t), (x + s, y - t), (x + s, y + t), (x + t, y + t),
                      (x + t, y + s), (x - t, y + s), (x - t, y + t), (x - s, y + t), (x - s, y - t), (x - t, y - t)],
                     fill=fill, outline=out, width=line)
    elif shape == "star":
        points = []
        for i in range(10):
            radius = s if i % 2 == 0 else s * 0.45
            angle = math.pi / 2 + i * math.pi / 5
            points.append((x + radius * math.cos(angle), y - radius * math.sin(angle)))
        draw.polygon(points, fill=fill, outline=out, width=line)
    elif shape == "bar":
        draw.rectangle([x - s, y - s * 0.35, x + s, y + s * 0.35], fill=fill, outline=out, width=3 * line)
    else:
        draw.ellipse([x - s, y - s, x + s, y + s], fill=fill, outline=out, width=3 * line)
        draw.ellipse([x - s * 0.4, y - s * 0.4, x + s * 0.4, y + s * 0.4], fill=out)


class BoardApplication:
    """The application: its position, what is picked up, its last move. Her side is the first, drawn at the bottom."""

    def __init__(self, family: Family, *, she_goes_first: bool = True, square: int = 64, margin: int = 80,
                 answers_in_s: float = 0.05, seed: int = 0, keeps_it_picked: bool = False,
                 lags_looks: int = 0, leaves_it_going: bool = False, glows: bool = False,
                 smooth: bool = False, shown_at: float = 1.0, hers_is_dark: bool = False,
                 keeps_early_moves: bool = False, light_side: tuple[int, int, int] = (250, 250, 250)) -> None:
        self.family = family
        #: The fill of the lighter side's pieces: near enough the light squares, it shows as little but their lines.
        self.light_side = light_side
        #: Whether her side is the darker one, as a board turned round for the other seat draws it.
        self.hers_is_dark = hers_is_dark
        #: Whether a piece of hers picked up on the other side's turn is shown where it might go, and a move made then
        #: is kept and played as soon as it is her turn, where the rules allow it.
        self.keeps_early_moves = keeps_early_moves
        self.early: tuple[tuple[int, int], tuple[int, int]] | None = None
        #: Whether it draws a glow below the piece the side to move must keep safe while that piece is attacked.
        self.glows = glows
        #: Whether its pieces' edges are smoothed against the ground below them, as a browser draws a vector image:
        #: a piece on a light square and the same piece on a dark one differ at their rims, while two on squares of one
        #: ground are drawn alike to the pixel.
        self.smooth = smooth
        #: The scale its window is shown at, as a window drawn at one size and shown at another is: at a scale that is
        #: not whole, no two squares fall on the pixels alike.
        self.shown_at = shown_at
        #: Whether the other side makes no move that ends the game while it has another. It knows the rules and she is
        #: learning them, so it can win in three moves.
        self.leaves_it_going = leaves_it_going
        #: Whether a second click on the piece picked up leaves it picked up, as many board applications do (a click
        #: there may begin a drag); a click on an empty square it may not go to puts it down.
        self.keeps_it_picked = keeps_it_picked
        #: For how many looks after what is picked up changes the board still shows what was picked up before, as a
        #: display that has not yet redrawn does.
        self.lags_looks = lags_looks
        self._shown_picked: tuple[int, int] | None = None
        self._lag_left = 0
        self.square = square
        self.margin = margin
        self.position = family.the_start()
        if not she_goes_first:
            self.position = Position(cells=self.position.cells, turn=SECOND, unmoved=self.position.unmoved)
        self.picked: tuple[int, int] | None = None
        #: Squares landed on so far by a move that takes over again, made a landing at a time.
        self.path: list[tuple[int, int]] = []
        self.last: set[tuple[int, int]] = set()
        self.answers_in_s = answers_in_s
        shapes = list(SHAPES)
        random.Random(seed).shuffle(shapes)
        self.shape = {kind: shapes[i % len(shapes)] for i, kind in enumerate(sorted(family.kinds))}
        self.clicks = 0
        self.made: list[Move] = []

    #: The window's size follows its squares': an application drawn larger or smaller draws its board so.
    @property
    def wide(self) -> int:
        return self.family.columns * self.square + 2 * self.margin

    @property
    def tall(self) -> int:
        return self.family.rows * self.square + 2 * self.margin

    def _centre(self, square: tuple[int, int]) -> tuple[float, float]:
        row, column = square
        return (self.margin + column * self.square + self.square / 2,
                self.margin + (self.family.rows - 1 - row) * self.square + self.square / 2)

    def _square_at(self, x: float, y: float) -> tuple[int, int] | None:
        column = int((x - self.margin) // self.square)
        row_seen = int((y - self.margin) // self.square)
        if 0 <= column < self.family.columns and 0 <= row_seen < self.family.rows:
            return self.family.rows - 1 - row_seen, column
        return None

    def draw(self, picked: tuple[int, int] | None | str = "now") -> np.ndarray:
        image = Image.new("RGB", (self.wide, self.tall), (28, 28, 32))
        draw = ImageDraw.Draw(image)
        offers = set()
        picked = self.picked if picked == "now" else picked
        if picked is not None:
            # As a board shows a move that lands more than once: its next landing.
            offers = {(m.via + (m.end,))[len(self.path)] for m in moves(self.family, self._as_if_hers())
                      if m.start == picked and list((m.via + (m.end,))[:len(self.path)]) == self.path}
        for row in range(self.family.rows):
            for column in range(self.family.columns):
                x0 = self.margin + column * self.square
                y0 = self.margin + (self.family.rows - 1 - row) * self.square
                light = (row + column) % 2 == 1
                colour = LIGHT if light else DARK
                if (row, column) in self.last:
                    colour = LAST_LIGHT if light else LAST_DARK
                if picked == (row, column):
                    colour = PICKED
                draw.rectangle([x0, y0, x0 + self.square - 1, y0 + self.square - 1], fill=colour)
        if self.glows and in_check(self.family, self.position):
            for square, (side, kind) in self.position.cells.items():
                if side != self.position.turn or not self.family.kind(kind).royal:
                    continue
                x, y = self._centre(square)
                _glow_below(image, int(x - self.square / 2), int(y - self.square / 2), self.square)
        for square, (side, kind) in self.position.cells.items():
            x, y = self._centre(square)
            fill = self.light_side if (side == FIRST) != self.hers_is_dark else (60, 55, 50)
            if self.smooth:
                _smoothly(image, self.shape[kind], int(x - self.square / 2), int(y - self.square / 2), self.square,
                          fill)
                continue
            _shape(draw, self.shape[kind], x, y, self.square * 0.34, fill, (20, 20, 20))
        for square in offers:
            x, y = self._centre(square)
            dot = self.square * 0.12
            draw.ellipse([x - dot, y - dot, x + dot, y + dot], fill=(90, 90, 90))
        if self.shown_at != 1.0:
            image = image.resize((round(self.wide * self.shown_at), round(self.tall * self.shown_at)), Image.BILINEAR)
        return np.asarray(image)

    def turns_round(self) -> None:
        """The board drawn from its other side, whose pieces are hers from then on: as an application that seats her at
        the darker side draws it once the game is begun."""
        def there(square: tuple[int, int]) -> tuple[int, int]:
            return self.family.rows - 1 - square[0], self.family.columns - 1 - square[1]

        other = {FIRST: SECOND, SECOND: FIRST}
        self.position = Position(
            cells={there(square): (other[side], kind) for square, (side, kind) in self.position.cells.items()},
            turn=other[self.position.turn], unmoved=frozenset(map(there, self.position.unmoved)))
        self.hers_is_dark = not self.hers_is_dark
        self.picked, self.path, self.last = None, [], set(map(there, self.last))

    async def look(self) -> np.ndarray:
        await asyncio.sleep(0.005)
        if self.picked != self._shown_picked and self._lag_left > 0:
            self._lag_left -= 1
            return self.draw(self._shown_picked)
        self._shown_picked = self.picked
        self._lag_left = self.lags_looks
        return self.draw()

    async def click(self, x_share: float, y_share: float) -> bool:
        self.clicks += 1
        square = self._square_at(x_share * self.wide, y_share * self.tall)
        if square is not None and self.position.turn != FIRST and self.keeps_early_moves:
            return self._early(square)
        if square is None or self.position.turn != FIRST:
            self.picked = None
            return True
        if self.picked is None:
            if square in self.position.cells and self.position.cells[square][0] == FIRST:
                self.picked = square
            return True
        if square == self.picked:
            if not self.keeps_it_picked:
                self.picked = None
            return True
        mine = [m for m in moves(self.family, self.position) if m.start == self.picked]
        landed = [*self.path, square]
        going = [m for m in mine if list((m.via + (m.end,))[:len(landed)]) == landed]
        chosen = [m for m in going if len(m.via) + 1 == len(landed)]
        if not chosen and not self.path:
            chosen = [m for m in mine if m.end == square]
        if chosen:
            self.path = []
            self.make(chosen[0])
            self.picked = None
            return True
        if going:
            self.path = landed
            return True
        if self.keeps_it_picked and square in self.position.cells and self.position.cells[square][0] == FIRST:
            self.picked = square
            return True
        self.picked = None
        self.path = []
        return True

    def _as_if_hers(self) -> Position:
        """The position, with the turn hers where a piece of hers may be picked up out of turn."""
        if not self.keeps_early_moves or self.position.turn == FIRST:
            return self.position
        return Position(cells=self.position.cells, turn=FIRST, unmoved=self.position.unmoved)

    def _early(self, square: tuple[int, int]) -> bool:
        picked, self.picked = self.picked, None
        if picked is None:
            if self.position.cells.get(square, (None,))[0] == FIRST:
                self.picked = square
        elif any(m.start == picked and m.end == square for m in moves(self.family, self._as_if_hers())):
            self.early = (picked, square)
        return True

    def make(self, move: Move) -> None:
        self.made.append(move)
        self.last = {move.start, move.end}
        self.position = after(self.family, self.position, move)
        if self.early is not None and self.position.turn == FIRST:
            early, self.early = self.early, None
            kept = next((m for m in moves(self.family, self.position) if (m.start, m.end) == early), None)
            if kept is not None:
                self.make(kept)

    async def answers(self, stop: asyncio.Event) -> None:
        """The other side: it moves, by searching its own rules, whenever it is its turn."""
        while not stop.is_set():
            await asyncio.sleep(0.02)
            if self.position.turn != FIRST and not outcome(self.family, self.position):
                move = search(self.family, self.position, seconds=self.answers_in_s).move
                if move is not None and self.leaves_it_going and self._ends_it(move):
                    move = next((m for m in moves(self.family, self.position) if not self._ends_it(m)), move)
                if move is not None:
                    self.make(move)

    def _ends_it(self, move: Move) -> bool:
        return bool(outcome(self.family, after(self.family, self.position, move)))
