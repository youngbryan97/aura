"""Playing a drawn world that waits for her, on a page of her own browser.

Some of what a page draws stands still until it is acted on: a puzzle, a maze, a box to be pushed. Waiting for such a page to
move, or timing her keys to it, is time lost, and every act in it counts. Where the picture is drawn on squares of a few colours
and stands still while she looks, she plays it act by act with core/agency/a_world_seen_in_parts.py: one key or one press, a look at
what came of it once the picture is at rest, and the next.

Which keys there are, how far along she is and whether it is lost are read from the page's own words. Nothing here knows a game.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import math
import re
import time
from dataclasses import dataclass, field
from statistics import median
from typing import Any

import numpy as np

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.a_world_that_waits import Act
from core.agency.the_controls_a_game_names import (
    a_legend_of_controls,
    controls_named_in,
    key_to_begin_again,
)
from core.perception.a_picture_that_waits import drawn_on_squares
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.wall_clock import monotonic_time
from core.skills.sovereign_browser_guide import words_of_the_page
from core.skills.sovereign_browser_one_question import it_moves

logger = logging.getLogger("Aura.PlayingWhatWaits")

__all__ = ["NO_FURTHER", "HerSeat", "how_far_it_says", "played_as_it_waits", "sits_down_to"]

#: Why she makes room for the rest of her: it still waits, and she has ended no stage of it for as long as her turn is.
NO_FURTHER = "I get no further with it for now"
#: How long she watches it stand still before she takes it to be waiting for her, in seconds.
STANDS_STILL_S = 1.0
#: How long she waits for something to be drawn where nothing is yet.
IS_DRAWN_S = 8.0
#: How long she waits for an act to show before anything has answered her here, and the least she waits after that.
UNANSWERED_S = LEAST_WAIT_S = 0.6
#: The least a picture that has changed has to stand still for the act to be over, and how many times the usual step from one
#: picture of this act to the next. One act may be shown in many pictures, some of them alike, and what is read among them is read
#: wrong. In five games up to 12 alike came in a row, and a busy computer shows them all more slowly.
AT_REST_S = 1.0
ALIKE_IN_A_ROW = 15
#: How many answers she has to have watched as long as that before she goes by how long the pauses within an answer are here, and the least
#: an answer then has to stand still. Each time one turns out not to have been over, she has to watch twice as many.
WATCHED = 8
A_MOMENT_S = 0.25
#: How many times the longest pause there has been within an answer a picture then stands still.
TIMES_THE_LONGEST = 2.0
#: How many of the last answers and pauses say how long the next may take. One that came late on a busy computer is forgotten in time.
LATELY = 30
#: How many times as long as it takes to keep a copy of all she knows she plays on before she makes the next.
COPIED_AFTER = 20.0
#: How often in a row she looks again before an act because the picture has changed since she read it.
LOOKS_AGAIN = 3
#: How many times the usual answer, or the usual pause between two changes of one act, she gives the next. She waits as long as
#: the longest there has been lately too, so one that was slow is not missed when it comes again.
TIMES_THE_USUAL = 3.0
#: The longest she waits for an answer to begin, or for the next change of one that has begun.
MOST_WAIT_S = 3.0
#: The longest a picture that goes on changing after an act is watched for its rest: past it, it does not wait for her. It stood
#: still before she began, so what goes on for long is most likely a long answer, drawn step by step.
COMES_TO_REST_S = 120.0
#: The keys most games take, tried where the page names none.
USUAL = ("up", "down", "left", "right", "space")
#: The least a square is wide in the picture, in pixels. Less, and it is a photograph or writing and no drawing on squares.
LEAST_WIDE = 3
#: How much of what the page says is read for how far along she is, in characters.
MOST_WORDS = 4000

_SO_FAR = re.compile(r"(\d+)\s*(?:of|/)\s*(\d+)")


def how_far_it_says(words: str) -> tuple[int, int] | None:
    """How far along the page says she is, and how far there is to go: "Level 2 of 9", "3/12"."""
    for found in _SO_FAR.finditer(words):
        at, of = int(found[1]), int(found[2])
        if at <= of:
            return at, of
    return None


@dataclass
class HerSeat:
    """Her eyes and her hand on one drawing of one page."""

    page: Any
    band: tuple[float, float, float, float]
    colours: list[tuple[int, int, int]] = field(default_factory=list)
    #: How many pixels a square of the drawing is wide, by the finest that has been seen in it.
    wide: int = 0
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    page_size: tuple[float, float] = (0.0, 0.0)
    #: How long it took to answer each act that it answered, and how long each pause was between two changes of one act.
    answers: list[float] = field(default_factory=list)
    pauses: list[float] = field(default_factory=list)
    #: How many answers she has watched for the whole rest, how many it takes, and how much of the drawing the largest of them changed.
    watched: int = 0
    to_watch: int = WATCHED
    largest: float = 0.0
    _eyes: Any = None
    _hand: Any = None

    async def sit(self) -> None:
        from core.perception.what_her_page_shows import the_page_size
        from core.skills.screen_pursuit_on_a_page import OnAPage, _pictures_of

        wide, tall = self.page_size = await the_page_size(self.page)
        left, top, right, bottom = self.band
        self.box = left * wide, top * tall, (right - left) * wide, (bottom - top) * tall
        self._eyes, self._hand = await _pictures_of(self.page, self.band), OnAPage(page=self.page, name="her own browser")

    async def leave(self) -> None:
        if self._eyes is not None:
            await self._eyes.close()

    async def words(self) -> str:
        return " ".join((await words_of_the_page(self.page))[:MOST_WORDS].split())

    async def looks(self) -> np.ndarray | None:
        """What is drawn, as the screen has it."""
        seen = await self._eyes.from_one_place()
        picture = seen[0] if isinstance(seen, tuple) else seen
        return None if picture is None else np.asarray(picture)[..., :3]

    def squares(self, drawn: np.ndarray) -> np.ndarray | None:
        """The drawing as squares, each colour by the number it was given when it was first seen here."""
        read = drawn_on_squares(drawn, self.wide)
        if read is None or read[2] < LEAST_WIDE:
            return None
        picture, colours, self.wide = read
        numbers = []
        for colour in map(tuple, colours.tolist()):
            if colour not in self.colours:
                self.colours.append(colour)
            numbers.append(self.colours.index(colour))
        squares: np.ndarray = np.array(numbers, np.int16)[picture]
        return squares

    @property
    def answered(self) -> bool:
        return bool(self.answers)

    @staticmethod
    def _as_long_as(times: list[float], least: float) -> float:
        """How long to wait for what has taken these times before. Never so long that a still picture looks like one that goes on."""
        return min(max(least, TIMES_THE_USUAL * median(times), max(times)), MOST_WAIT_S) if times else least

    async def at_rest(self, before: np.ndarray, began: float) -> np.ndarray | None:
        """The drawing once it stands still again after an act, or as it was where the act did nothing. None where it goes on."""
        least = UNANSWERED_S if not self.answers else LEAST_WAIT_S if len(self.answers) < WATCHED else min(A_MOMENT_S, LEAST_WAIT_S)
        waits, rests = self._as_long_as(self.answers[-LATELY:], least), AT_REST_S
        last, changed, steps, looked, until, share = before, 0.0, [], began, began + COMES_TO_REST_S, 0.0
        while (now := monotonic_time()) < until:
            seen = await self.looks()
            if seen is None:
                # One look that came to nothing says nothing of the game, and the time it took is none in which the game stood still.
                await asyncio.sleep(0.05)
                lost = monotonic_time() - looked
                began, changed, looked = began + lost, changed + lost if changed else 0.0, looked + lost
                continue
            looked = monotonic_time()
            if not np.array_equal(seen, last):
                if changed:
                    self.pauses.append(now - changed)
                    steps.append(now - changed)
                else:
                    self.answers.append(now - began)
                # A look that is of another size came another way, by a picture of the window where the drawing cannot be read: all of it is new.
                last, changed, share = seen, now, max(share, float((seen != before).any(-1).mean()) if seen.shape == before.shape else 1.0)
                rests = self._whole_rest(steps)
                if self.watched >= self.to_watch and share <= self.largest:
                    # One look takes as long as it takes: on a busy computer a moment has to hold a few of them all the same.
                    longest = max(self.pauses[-LATELY:], default=0.0)
                    rests = min(max(A_MOMENT_S, TIMES_THE_LONGEST * longest, TIMES_THE_USUAL * (looked - now)), rests)
            elif now - changed >= rests if changed else now - began >= waits:
                if changed and rests >= AT_REST_S:
                    self.watched, self.largest = self.watched + 1, max(self.largest, share)
                return seen
            await asyncio.sleep(0.01)
        logger.info("no rest in %.0f s: last change after %.1f s, %d answers, %d pauses", COMES_TO_REST_S, max(changed - began, 0.0), len(self.answers), len(self.pauses))
        return None

    def _whole_rest(self, steps: list[float]) -> float:
        """How long a picture has to stand still for an answer to be over, by the pauses lately and by the steps this one is drawn in."""
        return min(max(self._as_long_as(self.pauses[-LATELY:], AT_REST_S), ALIKE_IN_A_ROW * median(steps or [0.0])), MOST_WAIT_S)

    def had_not_come_to_rest(self) -> None:
        """What she took for the end of an answer was not."""
        self.watched, self.to_watch = 0, 2 * self.to_watch

    async def does(self, act: Act, shape: tuple[int, int]) -> bool:
        if act.at is None:
            return bool(await self._hand.press(act.key))
        return bool(await self._hand.click((act.at[1] + 0.5) / shape[1], (act.at[0] + 0.5) / shape[0], self.box))


async def _stands_still(seat: HerSeat) -> np.ndarray | None:
    """The drawing on squares, where it is one and stands still while she watches it."""
    until = monotonic_time() + IS_DRAWN_S
    while (first := await seat.looks()) is None or (first == first[0, 0]).all():
        # Nothing is drawn yet. The page may still be fetching it.
        if monotonic_time() >= until:
            return None
        await asyncio.sleep(0.1)
    if seat.squares(first) is None:
        return None
    until = monotonic_time() + STANDS_STILL_S
    while monotonic_time() < until:
        await asyncio.sleep(0.15)
        if not np.array_equal(await seat.looks(), first):
            return None
    return first


def _controls(words: str) -> tuple[tuple[str, ...], bool]:
    """The keys the page names, and whether the pointer is used. Where it names neither, the usual keys and the pointer."""
    named, pointer = controls_named_in(words, keys_without_words=(), during_play=True)
    again = key_to_begin_again(words)
    keys = dict.fromkeys([key for _name, key in a_legend_of_controls(words) if key] + [key for key in named if key != again])
    return (tuple(keys), pointer) if keys or pointer else (USUAL, True)


async def played_as_it_waits(page: Any, band: tuple[float, float, float, float], goal: str, ends_at: float, begin_again: Any,
                             for_a_stage: float = 0.0) -> dict[str, Any] | None:
    """Play what the page draws where it waits for her; None where it does not, or where she found nothing she can do in it.
    ``begin_again`` begins the page's thing again where no key of its own does. For each stage she ends she has ``for_a_stage``
    seconds from then on, where that is more than what is left: she stops where she gets no further, and not where she does."""
    play = await sits_down_to(page, band, begin_again, for_a_stage)
    if play is None:
        return None
    try:
        await play.on(ends_at)
        return play.came_to()
    finally:
        await play.seat.leave()


async def sits_down_to(page: Any, band: tuple[float, float, float, float], begin_again: Any, for_a_stage: float = 0.0) -> _Play | None:
    """Her play of what the page draws, not begun yet; None where it does not stand still, or is not drawn on squares. Whoever asked
    for it leaves its seat."""
    seat = HerSeat(page, band)
    await seat.sit()
    drawn = await _stands_still(seat)
    if drawn is None:
        await seat.leave()
        return None
    play = _Play(seat, begin_again, for_a_stage=for_a_stage)
    await play.opens(drawn)
    logger.info("it waits for her: %s squares, keys %s, pointer %s", play.world.picture.shape, play.world.keys, play.world.presses)
    return play


def _told(fault: Exception, where: str) -> None:
    """A part of her that failed as she played, on her own record of what went wrong."""
    record_degradation("a_world_that_waits", fault, action=f"goes on without {where}", classification=FallbackClassification.SAFE_FALLBACK)


@dataclass
class _Kept:
    """What she knew some acts ago, as she was about to do the first of them, and what each since has come to: from it what she knew before the
    last can be worked out again. To copy all she knows before every act would take longer than the acts, once she knows much."""

    world: WorldSeenInParts
    took: float
    at: float
    #: The stage the last act was done in.
    stage: int = 0
    since: list[tuple[Act, np.ndarray, int, bool]] = field(default_factory=list)

    def before_the_last(self) -> WorldSeenInParts:
        world = copy.deepcopy(self.world)
        for act, picture, stage, over in self.since[:-1]:
            world.acted(act, picture, stage, over)
            world.next()
        return world


@dataclass
class _Play:
    seat: HerSeat
    begin_again: Any
    world: WorldSeenInParts = field(default_factory=lambda: WorldSeenInParts(keys=(), tells=_told))
    keys: tuple[str, ...] = ()
    drawn: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3), np.uint8))
    says: str = ""
    stage: int = 0
    of: int = 0
    acts: list[dict[str, Any]] = field(default_factory=list)
    stages: list[int] = field(default_factory=list)
    lost: int = 0
    ended: str = ""
    stopped: str = ""
    #: What she knew before her last act: what came of it is learned anew where it was not over.
    before: _Kept | None = None
    #: How long she goes on after the end of a stage, at the least, in seconds.
    for_a_stage: float = 0.0

    async def opens(self, drawn: np.ndarray) -> None:
        self.says = await self.seat.words()
        self.keys, presses = _controls(self.says)
        self.world = WorldSeenInParts(keys=self.keys, presses=presses, tells=_told)
        self.drawn = drawn
        self._how_far()
        if (picture := self.seat.squares(drawn)) is not None:
            self.world.see(picture, self.stage)

    def _how_far(self) -> None:
        said = how_far_it_says(self.says)
        if said is not None:
            self.stage, self.of = said

    async def on(self, ends_at: float, turn: float = 0.0) -> None:
        """Plays on until it is over, or the time is. With a ``turn``, also until she has ended no stage for that many seconds."""
        looked_again, ended, further, self.stopped = 0, len(self.stages), monotonic_time(), ""
        while time.monotonic() < ends_at:  # on the clock of whoever gave it that time
            if turn and monotonic_time() - further >= turn:
                self.stopped = NO_FURTHER
                return
            act = await asyncio.to_thread(self.world.next)
            if looked_again < LOOKS_AGAIN and not await self._still_as_read():
                looked_again += 1
                if self.stopped or self.ended:
                    return
                continue
            looked_again = 0
            if act is None:
                self.stopped = "nothing left that I have not tried"
                return
            if act.key == "restart":
                if not await self._again():
                    return
                continue
            await self._keep()
            began = monotonic_time()
            if not await self.seat.does(act, self.world.picture.shape):
                self.stopped = "the page did not take what I did"
                return
            self.acts.append({"key": act.key, "at": act.at, "why": self.world.why})
            it_moves(f"{len(self.acts)} act(s), {len(self.stages)} stage(s)")
            if not await self._came_of(act, await self.seat.at_rest(self.drawn, began)):
                return
            if len(self.stages) > ended:
                ended, further = len(self.stages), monotonic_time()
                ends_at = max(ends_at, time.monotonic() + self.for_a_stage)

    async def looks_up(self) -> bool:
        """What is drawn now, taken in where another part of her has had the page and it is not as she last saw it. False where it no
        longer waits for her."""
        seen = await self.seat.looks()
        if seen is not None and np.array_equal(seen, self.drawn):
            return True
        drawn = await self.seat.at_rest(self.drawn, monotonic_time())
        picture = None if drawn is None else self.seat.squares(drawn)
        if drawn is None or picture is None:
            self.stopped = "it no longer waits for me"
            return False
        self.before, was = None, self.stage
        self.drawn, self.says = drawn, await self.seat.words()
        self._how_far()
        if self.stage > was:
            self.stages.append(len(self.acts))
        if picture.shape != self.world.picture.shape:
            self._looks_closer(picture)
        else:
            await asyncio.to_thread(self.world.see, picture, self.stage)
        return True

    def _square(self, at: tuple[float, float]) -> tuple[int, int] | None:
        """The square of the drawing at a place in the page's pixels; None beside it."""
        (left, top, wide, tall), (rows, columns) = self.seat.box, self.world.picture.shape
        square = math.floor((at[1] - top) / tall * rows), math.floor((at[0] - left) / wide * columns)
        return square if 0 <= square[0] < rows and 0 <= square[1] < columns else None

    def knows_what_comes_of(self, key: str, at: tuple[float, float] | None = None) -> bool:
        """Whether that act has been done before on what is drawn now, or is none that the thing is worked with. What waits for her
        does the same again, so there is nothing to find out by it. What only counts her acts is no part of it."""
        square = None if at is None else self._square(at)
        came, now = self.world.came, self.world.picture
        if at is not None and square is None:
            return False
        if not (self.world.presses if at is not None else key in self.world.keys):
            return True  # it is not worked with that
        same = self.world.counts if self.world.counts.shape == now.shape else np.zeros(now.shape, bool)
        return any(act == Act(key, square) and (was := came[n][1]).shape == now.shape and bool(((was == now) | same).all())
                   for n, (act, _picture, _stage, _over) in enumerate(came[1:]) if act is not None)

    async def saw(self, key: str, at: tuple[float, float] | None, began: float) -> None:
        """An act of another part of her, and what came of it, learned from as one of her own. ``at`` is where it was, in the page's pixels."""
        square = None if at is None else self._square(at)
        if at is not None and square is None:
            await self.looks_up()  # beside the drawing: no act in it
            return
        drawn = await self.seat.at_rest(self.drawn, began)
        self.acts.append({"key": key, "at": square, "why": "another part of me"})
        self.before = None
        await self._came_of(Act(key, square), drawn, begins_again=False)

    async def _keep(self) -> None:
        """What she knows is copied now and then, and what she does since is kept beside it."""
        now = monotonic_time()
        if self.before is None or now - self.before.at >= COPIED_AFTER * self.before.took:
            world = await asyncio.to_thread(copy.deepcopy, self.world)
            self.before = _Kept(world, monotonic_time() - now, monotonic_time())
        self.before.stage = self.stage

    async def _came_of(self, act: Act, drawn: np.ndarray | None, begins_again: bool = True) -> bool:
        """What came of an act is read and learned from. False where the play ends with it."""
        from core.language.how_a_game_ended import declares_a_win, how_it_ended

        picture = None if drawn is None else self.seat.squares(drawn)
        if drawn is None or picture is None:
            self.stopped = "it no longer waits for me"
            return False
        self.drawn, was = drawn, self.stage
        self.says = await self.seat.words()
        self._how_far()
        if declares_a_win(self.says):
            self.stages.append(len(self.acts))
            self.ended = "won"
            return False
        over = how_it_ended(self.says) == "lost"
        if picture.shape != self.world.picture.shape:
            self._looks_closer(picture)
        else:
            if self.before is not None:
                self.before.since.append((act, picture, self.stage, over))
            await asyncio.to_thread(self.world.acted, act, picture, self.stage, over)
        if self.stage != was:
            self.stages.append(len(self.acts))
            logger.info("stage %s of %s after %s acts", was, self.of, len(self.acts))
        if over:
            self.lost += 1
            return begins_again and await self._again()
        return True

    async def _still_as_read(self) -> bool:
        """Whether what is drawn is what she read last. Where it is not, the last act was not over: what she took from it is put
        aside, and she learns from what it came to."""
        seen = await self.seat.looks()
        if seen is None or np.array_equal(seen, self.drawn):
            return True
        logger.info("it went on changing after act %d", len(self.acts))
        self.seat.had_not_come_to_rest()
        drawn = await self.seat.at_rest(self.drawn, monotonic_time())
        if self.before is not None and self.before.since:
            if self.stage != self.before.stage and self.stages:
                self.stages.pop()
            self.world, self.stage = await asyncio.to_thread(self.before.before_the_last), self.before.stage
            await self._came_of(self.before.since.pop()[0], drawn)
            return False
        picture = None if drawn is None else self.seat.squares(drawn)
        if drawn is None or picture is None:
            self.stopped = "it no longer waits for me"
            return False
        self.drawn, self.says = drawn, await self.seat.words()
        self._how_far()
        if picture.shape != self.world.picture.shape:
            self._looks_closer(picture)
        else:
            self.world.see(picture, self.stage)
        return False

    async def _again(self) -> bool:
        """The stage begun again: by the key the page names for it, else the page's thing from the top."""
        key, began, before = key_to_begin_again(self.says), monotonic_time(), self.drawn
        self.before = None
        if key:
            await self.seat.does(Act(key), self.world.picture.shape)
            drawn = await self.seat.at_rest(before, began)
        else:
            await self.begin_again()
            drawn = await _stands_still(self.seat)
        picture = None if drawn is None else self.seat.squares(drawn)
        if drawn is None or picture is None:
            self.stopped = "it did not begin again"
            return False
        self.acts.append({"key": key or "from the top", "at": None, "why": "begun again"})
        self.drawn, self.says = drawn, await self.seat.words()
        self._how_far()
        if picture.shape != self.world.picture.shape:
            self._looks_closer(picture)
        else:
            self.world.see(picture, self.stage)
        return True

    def _looks_closer(self, picture: np.ndarray) -> None:
        """Something is drawn on finer squares than all there was before: what she had made out was made out too coarsely."""
        logger.info("drawn on finer squares than it looked: %s", picture.shape)
        self.before = None
        self.world = WorldSeenInParts(keys=self.keys, presses=self.world.presses, tells=_told)
        self.world.see(picture, self.stage)

    def came_to(self) -> dict[str, Any] | None:
        """What the play came to, as the play of any page is told; None where nothing in it answered her."""
        if not self.seat.answered:
            return None
        won = self.ended == "won"
        done = f"{len(self.stages)} of {self.of} stages" if self.of else f"{len(self.stages)} stages"
        return {
            "landed": len(self.acts), "moved": True, "played": self.ended, "completed": won, "last_seen": self.says[:400],
            "runs": [self.ended or "unread"], "won": won, "finished": won, "ok": won, "stages_ended_at": self.stages,
            "did": f"{done} in {len(self.acts)} acts", "stopped_because": self.stopped if not won else "",
            "as_it_happened": f"{done}; begun again {sum(one['why'] == 'begun again' for one in self.acts)} times",
        }
