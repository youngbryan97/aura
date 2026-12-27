"""What is there as she sees it: what of a picture on squares is a thing, which of them is hers, and what can be done."""
from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.a_row_that_runs_down import RowThatRunsDown
from core.agency.how_a_picture_is_taken_apart import (
    _but_for_the_wall,
    _ground_of,
    _how_fine,
    _inside_the_frame,
    _of_other_colours,
    laid_out_in,
)
from core.agency.how_near_it_comes import HowNear
from core.agency.one_in_her_place import InHerPlace
from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Rules, Shape
from core.agency.what_answers_as_one import lies_in
from core.agency.what_counts_her_steps import WhatCountsHerSteps
from core.agency.what_goes_as_she_goes import GoesAsSheGoes
from core.agency.what_is_made_of_a_part import MadeOfAPart
from core.agency.what_lies_there_then import Floor, Held
from core.agency.what_she_knows_of_her_goings import KnowsWhatHerGoingsDo
from core.agency.what_she_knows_of_presses import KnowsWhatPressesDo
from core.perception.a_picture_that_waits import (
    Patch,
    patches,
    whole_things,
)
from core.perception.what_has_been_seen import UNSEEN
from core.perception.what_is_laid_in_cells import Board

__all__ = ["Act", "End", "SeesWhatIsThere"]

logger = logging.getLogger("Aura.AWorldThatWaits")

#: The most of the picture a thing that answers to her can be. More, and it is the view that moved.
LARGEST = 0.25
#: The most of the picture the box round one thing covers. What reaches further is where she is, and is known by its colours.
A_THING = 0.125
#: The part of her thing that has to show for it to be known where it is looked for.
STILL_KNOWN = 0.6
#: What a press on a cell of a board with nothing on it did is kept under.
A_CELL = ("cell",)
#: How many bare places she presses across the picture where nothing drawn is left to press.
BARE = 16
#: How much of her has to lie beside what is there to tell that it is she.
A_PART = 0.25
#: The least that a thing is long, where two of them touch.
SHORTEST = 3
#: How much of the colours of one thing another that touches it may have.
IN_COMMON = 0.1
#: How many places in a row, one and the other by turns, say that she goes to and fro.
TO_AND_FRO = 5


@dataclass(frozen=True)
class Act:
    """A key by its name, a press at a square, or the stage begun again ("restart")."""

    key: str
    at: Place | None = None

    @property
    def where(self) -> Place:
        """The square of a press. No other act has one."""
        if self.at is None:
            raise LookupError(f"{self.key} is done nowhere in particular")
        return self.at


@dataclass(frozen=True)
class End:
    """Something a stage may be for: every thing of one kind brought to a thing of another."""

    brought: Shape
    to: Shape


@dataclass
class SeesWhatIsThere(KnowsWhatPressesDo, KnowsWhatHerGoingsDo):
    """What is there as she sees it: what of the picture is a thing, which of them is hers, and what can be done."""

    keys: tuple[str, ...]
    presses: bool = False
    rules: Rules = field(default_factory=Rules)
    picture: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.int16))
    ground: int = 0
    #: The colour she leaves behind her where she goes, once she has gone somewhere.
    floor: int | None = None
    #: The ground she has gone about on, as it was last.
    walks_on: int | None = None
    #: In which colours she has gone by which keys.
    gone_by: dict[frozenset[int], set[str]] = field(default_factory=dict)
    #: The colours that showed when a stage was last begun.
    shown_before: set[int] = field(default_factory=set)
    stage: int = 0
    acts: int = 0
    #: Her own thing: how it is drawn, and where it is. The way it was last sent, and what it holds.
    body: Shape | None = None
    at: Place = (0, 0)
    #: Where it was as the stage began.
    first: Place | None = None
    #: How she looked then.
    first_look: Shape | None = None
    #: The other things as the stage began, and how often it has been begun again to bring them where they belong.
    things_first: list[tuple[Shape, Place]] = field(default_factory=list)
    #: The key that does to what she is on what a press there would, once one has.
    as_a_press: str | None = None
    begun_again: int = 0
    #: What she has brought where since the stage began, in order, and in which orders that has come to nothing at this stage.
    brought_there: list[tuple[Shape, Place]] = field(default_factory=list)
    came_to_nothing: set[tuple[tuple[Shape, Place], ...]] = field(default_factory=set)
    #: Where what goes by her doing has lain since the stage began: what she set out to bring somewhere may never have come there.
    has_lain: set[tuple[Shape, Place]] = field(default_factory=set)
    #: What the stage might have been for, and was not: all of it lay in the one place there is for it, and the stage went on.
    came_about: set[End] = field(default_factory=set)
    still_first: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.int16))
    #: The key she has used where she is, that took her nowhere; the places she has left something by one, and whether one has left nothing.
    did_here: str = ""
    put_at: set[Place] = field(default_factory=set)
    put_none: bool = False
    #: The floors, by their colour, that the whole of a tail this long has lain on without the stage ending.
    lain_on: set[tuple[int, int]] = field(default_factory=set)
    #: The kinds that have gone all at once: each is one thing, whatever smaller ones could be laid out so.
    went_whole: set[Shape] = field(default_factory=set)
    #: The things that are out of sight, by their kind.
    missing: Counter[Any] = field(default_factory=Counter)
    #: What is marked, as a press on it left it, with what then showed about it, and what was pressed while one so cut was marked.
    taken: Patch | None = None
    marks: np.ndarray | None = None
    pressed_with: set[tuple[tuple[Any, ...], tuple[Any, ...]]] = field(default_factory=set)
    #: What a press changed on what it was on, by the square: what was there and what is. How often that was as before once another
    #: was pressed, as a mark goes, and how often it stayed, as what has been turned or changed does.
    marked: dict[Place, tuple[int, int]] = field(default_factory=dict)
    marks_went: int = 0
    marks_stayed: int = 0
    #: The keys that take hold of what is beside her: where she stands has no part in it, as it has where she takes up what she is on.
    holds_beside: set[str] = field(default_factory=set)
    #: How often she did what she had done before with things standing the same, since the stage was last begun.
    rounds: int = 0
    stage_seen: int = -1
    facing: str = ""
    held: int | None = None
    #: What went along with her at her last act.
    brought: list[Shape] = field(default_factory=list)
    #: The other things on the ground, as the stage began, and where each is now.
    things: list[tuple[Shape, Place]] = field(default_factory=list)
    #: The picture with her thing and everything that can be moved taken away, as far as she has seen under them.
    still: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.int16))
    #: Squares that change whatever she does: a bar that counts her acts.
    counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    #: By what colour went to what: the strips that did, first and last row, first and last column, in order.
    counted: dict[tuple[int, int], list[tuple[int, int, int, int]]] = field(default_factory=lambda: defaultdict(list))
    went_back: Counter[Any] = field(default_factory=Counter)
    #: The strips that changed at her last act, and what goes by her steps alone.
    strips: dict[tuple[int, int], tuple[int, int, int, int]] = field(default_factory=dict)
    her_steps: WhatCountsHerSteps = field(default_factory=WhatCountsHerSteps)
    #: The picture as it was drawn before her last act and after it, with nothing in it read as one or left out.
    drawn_before: np.ndarray | None = None
    drawn_now: np.ndarray | None = None
    #: Which ways a thing beside her has gone with her, that she had not known to hold.
    came_along: dict[Shape, set[Place]] = field(default_factory=dict)
    #: Every place she has left since the stage began, the last one last.
    walked: list[Place] = field(default_factory=list)
    #: The places she has come to on this stage, by which key, and how each looked as she did.
    came_onto: dict[tuple[Place, str], bytes] = field(default_factory=dict)
    #: The same for each other way she has looked on this stage.
    came_onto_as: dict[Shape, dict[tuple[Place, str], bytes]] = field(default_factory=dict)
    #: The step of the last key, and the things that stood where it was to take her, as they were before it.
    key_goes: Place | None = None
    went_from: list[tuple[Shape, Place]] = field(default_factory=list)
    #: Where she has come out on this stage, by coming to where.
    leads_to: dict[Place, Place] = field(default_factory=dict)
    #: Presses that sent a thing somewhere: on what, which thing, where it was, where the press was, and the step it went.
    sent: list[tuple[tuple[Any, ...], Shape, Place, Place, Place]] = field(default_factory=list)
    #: The keys that are drawn on the page, by the kind of piece each is, and where each is pressed.
    buttons: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    where_pressed: dict[str, Place] = field(default_factory=dict)
    pressed: dict[tuple[Any, ...], Counter[Any]] = field(default_factory=lambda: defaultdict(Counter))
    #: Where each key was tried while it had taken her nowhere.
    tried_at: dict[str, set[Place]] = field(default_factory=lambda: defaultdict(set))
    tried: dict[bytes, dict[Act, bytes]] = field(default_factory=lambda: defaultdict(dict))
    #: What is left to do in each state of this stage, the likeliest first, and the state the stage begins in.
    open: dict[bytes, list[tuple[int, Act]]] = field(default_factory=dict)
    #: What goes about by itself and did her nothing where it was thought to.
    harmless: set[Shape] = field(default_factory=set)
    #: How often the stage was lost by an act in a state, for as long as the act has not come off there.
    lost: Counter[tuple[bytes, Act]] = field(default_factory=Counter)
    began: bytes = b""
    #: Where she stood in each state she has acted in and how she looked, and how what she was about to come onto looked when it kept
    #: her, looking as she did, where she was, and when it did not.
    stood_in: dict[bytes, tuple[Place, Shape]] = field(default_factory=dict)
    kept_by: set[tuple[Shape, bytes]] = field(default_factory=set)
    #: How the thing that was hers looked before there was none.
    last_look: Shape | None = None
    #: How she looked before she came to where something else lies, for as long as what shows there is of both.
    covered: Shape | None = None
    #: What shows on her that is not as she is drawn, where she was as it began to, and the things she had come onto there.
    on_her: tuple[frozenset[tuple[Place, int]], Place, frozenset[Shape]] | None = None
    #: What kept her out and what let her in, colours and things, in each other way she has looked.
    as_she_looked: dict[Shape, tuple[Counter[Any], set[Shape], Counter[Any], set[Shape]]] = field(default_factory=dict)
    let_by: set[tuple[Shape, bytes]] = field(default_factory=set)
    #: The board the stage is laid out as, if it is one.
    board: Board | None = None
    #: What did not go before her, as she looked then, though there was room behind it, and by which keys.
    stayed_put: dict[tuple[Shape, Shape], set[str]] = field(default_factory=lambda: defaultdict(set))
    #: What she has done, and how things stood, since the stage was last begun.
    this_time: set[tuple[bytes, Act]] = field(default_factory=set)
    #: The states of this stage she has begun it again from, as something could be done from its beginning and not from there.
    begun_from: set[bytes] = field(default_factory=set)
    #: How often she has set out from a state to do the same acts, on this stage.
    often_from: Counter[Any] = field(default_factory=Counter)
    #: By what she was going by: how many acts have come to nothing she had not had before her on this stage, how many
    #: acts it was that went to try what was untried, and how many of the present go have come to nothing new yet.
    in_vain_by: Counter[str] = field(default_factory=Counter)
    #: And in how many goes at it.
    goes_in_vain: Counter[str] = field(default_factory=Counter)
    this_go: int = 0
    near: HowNear = field(default_factory=HowNear)
    went_to_try: int = 0
    #: How often an act was tried for being likely in that degree, and how often it came to something she had not had before her.
    tries_of: Counter[int] = field(default_factory=Counter)
    new_of: Counter[int] = field(default_factory=Counter)
    trying: int | None = None
    ended: list[End] = field(default_factory=list)
    #: What she came onto as a stage ended, by what it was: the things, and the colours that are of no thing.
    ended_on: list[frozenset[Shape | int]] = field(default_factory=list)
    #: What came to look like something a stage has ended on, as it looked before, over all the stages; and where on this one such a thing has been.
    ends_while_shut: set[Shape] = field(default_factory=set)
    ends_there: set[tuple[Shape, Place]] = field(default_factory=set)
    #: What lay there still as a stage ended, over all the stages: a stage can end without all of its kind having been taken.
    left_lying: set[Shape] = field(default_factory=set)
    #: Which key did nothing from which of her looks, and where; and what she has been on in which of them.
    nothing_came: set[tuple[int, str, Place]] = field(default_factory=set)
    looked_on: set[tuple[Shape, int]] = field(default_factory=set)
    #: Which of those she has come onto on this stage, and how things were then, and it did not end.
    not_yet: set[tuple[frozenset[Shape | int], tuple[Hashable, ...]]] = field(default_factory=set)
    #: How many of each kind of thing she has taken on this stage.
    took: Counter[Shape] = field(default_factory=Counter)
    #: What had come to what as a stage ended, of the things that go about by themselves, with what she had come onto herself,
    #: and what each has been led to in vain.
    led: list[tuple[Shape, Shape | int, frozenset[Shape | int]]] = field(default_factory=list)
    led_in_vain: set[tuple[Shape, Shape | int]] = field(default_factory=set)
    #: What else goes as she goes, and how.
    goes_too: GoesAsSheGoes = field(default_factory=GoesAsSheGoes)
    in_her_place: InHerPlace = field(default_factory=InHerPlace)
    #: What her acts make of a part of the picture that is shown how to look.
    made_of_a_part: MadeOfAPart = field(default_factory=MadeOfAPart)
    #: Where she came to last, and onto what.
    stands_on: tuple[Place, frozenset[Any]] = ((-1, -1), frozenset())
    #: What goes as she does that she is leading to a place it fits, with that, the place of hers it takes and what was hers; and how often on this stage
    #: she has come to there in vain.
    leads_it: tuple[Shape, Place, Place, Shape] | None = None
    led_to_fit: Counter[tuple[Shape, Place]] = field(default_factory=Counter)
    #: Where a press has lost this stage, by what was drawn there then, and how often since one there went well.
    lost_at: dict[Place, Counter[tuple[Any, ...]]] = field(default_factory=dict)
    #: How many ways of standing a press there has left as they were in this stage, and where one has not.
    silent_at: Counter[Place] = field(default_factory=Counter)
    #: The squares of what has been pressed in this stage, wherever on it that was.
    pressed_once: set[Place] = field(default_factory=set)
    #: How often a press on bare ground (False), and one on another square of what had been pressed (True), last came to nothing new.
    in_vain: Counter[bool] = field(default_factory=Counter)
    answered_at: set[Place] = field(default_factory=set)
    #: Where a press has changed something further off and nothing there or round about: what is pressed there is a button.
    buttons_at: set[Place] = field(default_factory=set)
    #: What she has been on since the stage last began, by where it is.
    been: set[Place] = field(default_factory=set)
    #: What looked otherwise by then, as she came over it: what an act of hers had opened, and she has not taken it by going through.
    not_as_it_was: set[tuple[Shape, Place]] = field(default_factory=set)
    #: The same by the colours she had then, where she has others now, and those she had as the stage began.
    been_as: dict[frozenset[int], set[Place]] = field(default_factory=dict)
    came_as: frozenset[int] = frozenset()
    going_for: End | None = None
    #: How often a thing has been left as near as it could be brought to where it is wanted, by what for and where.
    brought_nearer: Counter[tuple[End, Place]] = field(default_factory=Counter)
    #: Where she is on her way to leave one for another to take on, and how many keys that still was.
    on_her_way: tuple[End, Place, int] | None = None
    #: Where each kind lies in the picture that is being cut into things.
    lies_in_it: dict[Shape, list[Place]] = field(default_factory=dict)
    #: The things that are where they belong, as far as she can tell by what ended an earlier stage.
    settled: set[tuple[Shape, Place]] = field(default_factory=set)
    given_up: set[End] = field(default_factory=set)
    #: How her thing has stood with its like parts on another's, and could not be brought to.
    met: set[tuple[Shape, Place]] = field(default_factory=set)
    #: The things that go about by themselves, each where it was when last seen to go, so that she knows which way it is going.
    seen_going: set[tuple[Shape, Place]] = field(default_factory=set)
    #: Where each of them that undoes her is to be after the act that is being done.
    due: dict[tuple[Shape, Place], frozenset[Place]] = field(default_factory=dict)
    #: By what step each of them that has gone came where it is: two that look alike may go two ways. And by what step each has set out, at the
    #: first act of a try at this stage.
    came_by: dict[tuple[Shape, Place], Place] = field(default_factory=dict)
    sets_out: dict[tuple[Shape, Place], Place] = field(default_factory=dict)
    #: Where on this stage each of them has turned back, coming that way, though nothing that shows was in its way.
    turned: set[tuple[Shape, Place, Place]] = field(default_factory=set)
    #: Which look her last act came of, and those that stages have ended by, the last first.
    by: str = ""
    #: What she was going for as a thing that goes about crossed her way.
    still_for: str = ""
    ended_by: list[str] = field(default_factory=list)
    #: The things she has pressed on to see what they are joined by, each by its outline and where it lay.
    asked_of: set[tuple[frozenset[Place], Place]] = field(default_factory=set)
    #: What has been pressed on this stage where it stands, and nothing came of it.
    unanswered: set[tuple[Shape, Place]] = field(default_factory=set)
    #: Where those stand that were hers one after another, none of them having done anything since.
    just_left: set[Place] = field(default_factory=set)
    #: The whole she is building: each piece as it lies, and as it is to lie.
    building: list[tuple[tuple[Shape, Place], tuple[Shape, Place]]] | None = None
    #: The colours that only mark which thing is hers.
    marked_by: set[int] = field(default_factory=set)
    #: The looks of the things that a press has made hers.
    chosen: set[Shape] = field(default_factory=set)
    #: What went another way than the key is named for: by the key, the thing and the step.
    went_by_itself: list[tuple[str, Shape, Place]] = field(default_factory=list)
    #: What has once been put somewhere far off by an act: a hole it came to may have led there.
    was_put: set[Shape] = field(default_factory=set)
    #: The kinds, by their colours and how many squares, that are known not to answer to her keys.
    not_hers: set[Hashable] = field(default_factory=set)
    #: From where which key took her nowhere in this stage, with how what is there looked.
    stopped: dict[tuple[Place, str, Held], bytes] = field(default_factory=dict)
    #: How many acts in a row she has let those do who go about by themselves, and where she has left things for them to take on.
    waited: int = 0
    #: How many acts she has done since the stage began.
    acts_here: int = 0
    handed_on: dict[Place, tuple[Shape, Place]] = field(default_factory=dict)
    #: Where those were that have gone out of sight and are not back.
    gone_from: dict[Shape, list[Place]] = field(default_factory=lambda: defaultdict(list))
    #: What others have taken off a place it was wanted at: they do not work to the end she does.
    taken_off: set[Shape] = field(default_factory=set)
    #: Those that all there was to bring lay in while the stage went on.
    not_enough: set[tuple[Shape, Place]] = field(default_factory=set)
    #: How things stood where no order was found to bring all of them where they are wanted, and how many more ways are to be looked for.
    no_order: set[tuple[tuple[tuple[Shape, Place], ...], Place, int]] = field(default_factory=set)
    looks_left: int = 0
    #: At which act of the stage what goes about by itself last came to where it stands.
    came_at: dict[tuple[Shape, Place], int] = field(default_factory=dict)
    #: Where each key has taken her from where on this stage, by how everything else stood.
    has_gone: dict[bytes, dict[tuple[Place, str], Place | None]] = field(default_factory=dict)
    #: For how many acts what goes about by itself has stood where a try of this stage found it, before it went or the try was over.
    stood_for: dict[tuple[Shape, Place], int] = field(default_factory=dict)
    #: What she is going to do, each act with where her thing should be after it. Where it comes out otherwise the rest is dropped.
    plan: deque[tuple[Act, Place | None]] = field(default_factory=deque)
    foreseen: Place | None = None
    #: The way she set out on last, with how things should stand after each act of it.
    sets_out_on: list[tuple[str, Any]] = field(default_factory=list)
    #: Whether she is looking for a way that need not be a careful one, for want of acts.
    in_haste: bool = False
    #: Whether what she has left to go on with has been reckoned with in that.
    has_enough: bool = False
    #: The row of marks that runs down as she acts, if there is one.
    running_down: RowThatRunsDown = field(default_factory=RowThatRunsDown)
    #: Where the one stood last that she goes after, how near she has been to it, at which act of the stage, and how many there were.
    after: tuple[Place, int, int, int] | None = None
    #: What her last key had her run against, by which step, and from where.
    ran_at: tuple[tuple[Shape, Place], Place, Place] | None = None
    #: Where that one has been of late, the last at the end.
    its_way: deque[Place] = field(default_factory=lambda: deque(maxlen=TO_AND_FRO))
    #: Where she has been of late, the last at the end.
    lately: deque[Place] = field(default_factory=lambda: deque(maxlen=TO_AND_FRO))
    #: The stage with what her acts swing elsewhere looking otherwise, as worked out for the move she is choosing.
    swung_to: dict[tuple[Any, ...], tuple[Floor, np.ndarray]] = field(default_factory=dict)
    #: What the stage is begun again for.
    begins_with: tuple[Act, ...] = ()
    why: str = ""
    #: Every act so far, in order.
    _acts_done: list[Act] = field(default_factory=list)
    #: After how many acts she last forgot what she had tried on a stage, all of it having been tried.
    forgot_at: int = -1
    #: How she looked and what she was about when what she goes on with ran out, and how often it has while she was.
    was_about: tuple[Shape, str] | None = None
    ran_out_at: Counter[tuple[Shape, str]] = field(default_factory=Counter)

    @property
    def hers(self) -> Shape:
        """Her own thing, for whoever has seen to it that she has one."""
        if self.body is None:
            raise LookupError("nothing here is known to be hers")
        return self.body

    def see(self, picture: np.ndarray, stage: int = 0) -> None:
        """A picture come to by no act of hers: the first, or the first of a stage."""
        lay = self.still if stage == self.stage_seen and self.still.shape == picture.shape else None
        self.picture, self.stage, self.still = picture, stage, picture.copy()
        self.ground = self.floor if self.floor is not None and self._is_there(self.floor, picture) else _ground_of(picture)
        if self.rules.kept_out[self.ground] or any(kept_out[self.ground] for kept_out, *_rest in self.as_she_looked.values()) and not self.rules.let_in[self.ground]:
            # There may be more wall than floor. What has kept her out, however she looked then, is no ground, and what has let her in most is.
            self.ground = next((colour for colour in (self.walks_on, *(one for one, _often in self.rules.let_in.most_common())) if self._is_there(colour, picture)), self.ground)
        elif self.walks_on not in (None, self.ground) and not self.rules.let_in[self.ground] and (
                self.walks_on in self._stands_in(picture) or stage != self.stage_seen and self.ground in self.shown_before and self._is_there(int(self.walks_on or 0), picture)):
            # Most of the picture may lie outside the place she is in, or be the walls of it. She may begin with walls all round her, of a
            # colour that was there on the stage before, where she went about on another.
            self.ground = int(self.walks_on or 0)
        self.shown_before = {int(colour) for colour in np.unique(picture)}
        self.plan.clear()
        self.been = set()
        self.not_as_it_was = set()
        self.been_as.clear()
        self.rounds = 0
        self.taken = None
        self.marked = {}
        self.seen_going.clear()
        self.came_by.clear()
        self.building = None
        self.asked_of.clear()
        self.unanswered.clear()
        self.just_left.clear()
        self.missing.clear()
        self.took.clear()
        self.facing, self.held, self.going_for = "", None, None
        self.settled.clear()
        self.brought_nearer.clear()
        self.on_her_way = None
        self.waited = self.acts_here = 0
        self.after = None
        self.its_way.clear()
        self.ran_at = None
        self.handed_on.clear()
        self.brought_there.clear()
        self.has_lain.clear()
        self.gone_from.clear()
        self.came_at.clear()
        self.not_enough.clear()
        self.taken_off.clear()
        self.given_up.clear()
        self.this_time.clear()
        self.met.clear()
        if self.counts.shape != picture.shape:
            self.counts = np.zeros(picture.shape, bool)
        if self.body is not None and not self._is_as_she_began(picture, stage) and not self._found(picture, self.at):
            earlier = next((look for look in self.as_she_looked if look.found(picture)), None)
            if earlier is None:
                self.last_look, self.body = self.body, None
            else:
                self._is_now(earlier)
                self._found(picture, self.at)
        if stage != self.stage_seen:
            self.not_yet.clear()
            self.stood_for.clear()
            self.has_gone.clear()
        self.nothing_came.clear()
        self.rules.by_look.begin(picture)
        if self.rules.by_look.holds:
            if self.rules.by_look.now is None:
                self.body = None
            else:
                look, self.at = self.rules.by_look.now
                self.body = self.rules.by_look.looks[look]
        if stage != self.stage_seen and self.body is not None and (whole := self._of_which_she_is_a_part(picture)) is not None:
            shape, at = Shape.of(whole)
            self._is_now(shape)
            self.at = at
        self.things = self._things_in(picture)
        for kind, at in self.things:
            if lay is not None and (kind in self.rules.pushed or kind in self.rules.carried or kind in self.rules.alive):
                # What was seen to lie under it when it had gone from there lies under it now.
                for place, colour in kind.squares(at).items():
                    if lay[place] != colour:
                        self.still[place] = lay[place]
        self._which_buttons(picture)
        self._without_her_own()
        self.first = self.at if self.body is not None else None
        self.first_look = self.body
        if self.body is not None:
            self.rules.fears_as(self.body)
        self.came_as = frozenset() if self.body is None else self.body.colours
        self.things_first, self.still_first = list(self.things), self.still.copy()
        self.begun_again, was_stage = self.begun_again if stage == self.stage_seen else 0, self.stage_seen
        self.stage_seen = stage
        self.in_her_place.begin(stage != was_stage)
        if stage != was_stage:
            self.made_of_a_part.begin(picture)
        self.stands_on = (-1, -1), frozenset()
        self.pressing.begin(picture, self.ground, ended=stage > was_stage >= 0)
        self.copying.begin()
        self.differing.begin()
        self.each_place.begin()
        self.known.begin()
        self.walked.clear()
        self.did_here, self.put_none = "", False
        self.put_at.clear()
        self.joining.begin()
        self.coming.begin()
        self.leaping.begin()
        self.going_round.begin()
        self.painting.begin(None if self.body is None else self._how_she_looks(picture, self.at))
        self.sending.begin()
        self.with_her.begin()
        self.changed_elsewhere.begin()
        self.her_steps.begin()
        self.clock.counts = self.counts
        self.clock.begin(picture, self._her_doing(), stage == was_stage)
        if stage != was_stage:
            self.swings.begin()
            self.came_onto.clear()
            self.came_onto_as.clear()
            self.leads_to.clear()
            self._two_that_send()
            self.came_to_nothing.clear()
            self.came_about.clear()
        self.lately.clear()
        self.under_one_look.begin(self._look(picture))
        self.began = self.state(picture)
        self.open.setdefault(self.began, self._what_can_be_done(picture))
        self.plan.extend((act, None) for act in self.begins_with if stage == self.stage)
        self.begins_with = ()

    def _two_that_send(self) -> None:
        """Where two things of a kind lie that has sent her to another like it, each is taken to send her to the other until it does not."""
        for kind, (down, across) in self.rules.sends.items():
            lie = [(at[0] + down, at[1] + across) for one, at in self.things if one == kind]
            if len(lie) == 2:
                self.leads_to.update({lie[0]: lie[1], lie[1]: lie[0]})

    def _of_which_she_is_a_part(self, picture: np.ndarray) -> dict[Place, int] | None:
        """A new stage may have her in a larger form. Where what looks as she did goes on past it in her one colour, all of that is hers."""
        from scipy import ndimage

        squares = {} if self.body is None else self.body.squares(self.at)
        if len(set(squares.values())) != 1:
            return None
        colour, where = next(iter(squares.values())), next(iter(squares))
        numbered, _many = ndimage.label(picture == colour)
        whole = np.argwhere(numbered == numbered[where])
        if not len(squares) < len(whole) <= LARGEST * picture.size:
            return None
        return {(int(down), int(across)): colour for down, across in whole}

    def _her_doing(self) -> set[Place]:
        """The squares that look as they do for where she is, or for where she has brought something."""
        if self.body is None:
            return set()
        brought = {place for kind, at in self.things if kind in self.rules.pushed or kind in self.rules.carried for place in kind.squares(at)}
        return self.body.squares(self.at).keys() | brought

    def comes_into_view(self, picture: np.ndarray) -> None:
        """More of the place shows than did. What shows for the first time is taken to have been there as it is."""
        fresh = (self.picture == UNSEEN) & (picture != UNSEEN)
        if not fresh.any():
            return
        before = np.where(fresh, picture, self.picture)
        self.still[fresh] = picture[fresh]
        # A thing that showed in part is looked at again whole.
        self._look_afresh(before, fresh)
        self.picture = before
        self.plan.clear()

    def _look_afresh(self, picture: np.ndarray, where: np.ndarray) -> None:
        """What lies at a part of the picture, or against it, as it is cut now."""
        held = None if self.held is None else self.things[self.held]

        def lies_there(one: tuple[Shape, Place]) -> bool:
            return any(where[max(down - 1, 0):down + 2, max(across - 1, 0):across + 2].any() for down, across in one[0].squares(one[1]))

        self.things = [one for one in self.things if one == held or not lies_there(one)]
        known = {place for kind, at in self.things for place in kind.squares(at)}
        self.things += [one for one in self._things_in(picture) if lies_there(one) and not known & one[0].squares(one[1]).keys()]
        self.held = None if held is None else self.things.index(held)

    def _things_in(self, picture: np.ndarray, with_her: bool = False) -> list[tuple[Shape, Place]]:
        """What stands on the ground, each thing whole, and her own where that is asked for. Of what is too large to be one, a wall with a mark against it, what is
        of another colour than most of it stands for itself."""
        found = []
        self.lies_in_it = {}
        picture = np.where(picture == UNSEEN, self.ground, picture if with_her else self._but_for_her_figure(picture))
        if self.body is not None and not with_her and not self.rules.by_look.holds:
            for place in self.body.squares(self.at):
                picture[place] = self.ground
        for kind in self.rules.specks:
            for at in kind.alone(picture):
                for place in kind.squares(at):
                    picture[place] = self.ground
        places = self._her_places()
        left, inside = whole_things(self._but_for_other_floors(picture), self.ground, places), _inside_the_frame(picture)
        while left:
            squares = left.pop()
            kind, at = Shape.of(squares)
            apart = self._known_in(squares, kind, picture)
            if apart:
                left += apart
                continue
            if kind.tall * kind.wide <= A_THING * inside:
                found.append((kind, at))
            elif len(kind.colours) > 1:
                parts = whole_things(_but_for_the_wall(squares, picture.shape), EDGE, places)
                # Where nothing came off, what most of it is lies shut in by the rest: a floor with its walls round it.
                left += parts if len(parts) != 1 or len(parts[0]) < len(squares) else whole_things(_of_other_colours(squares, picture.shape), EDGE, places)
        return found

    def _her_places(self) -> tuple[Place, Place] | None:
        """Where the places lie that she goes to, and how large they are, where each step of hers takes her on by just her own size."""
        if self.body is None or not self.rules.steps:
            return None
        size = self.body.tall, self.body.wide
        steps = [step for key in self.keys if (step := self.rules.step(key)) is not None and step != (0, 0)]
        return (self.at, size) if steps and all(abs(one) in (0, whole) for step in steps for one, whole in zip(step, size, strict=True)) else None

    def _other_floors(self) -> set[int]:
        """The colours besides the ground that have let her in and never kept her out, and that nothing has which goes somewhere."""
        rules = self.rules
        goes_about = {colour for kind in (*rules.alive, *rules.pushed, *rules.carried) for colour in kind.colours}
        return {one for one, often in rules.let_in.items() if often and not rules.kept_out[one] and isinstance(one, int)} - {self.ground, EDGE} - goes_about

    def _but_for_other_floors(self, picture: np.ndarray) -> np.ndarray:
        """The picture with every floor for ground: a colour that has let her in and never kept her out is one wherever there is room
        for her on it. What lies on it stands for itself, as it does on the ground."""
        from scipy import ndimage

        if self.body is None:
            return picture
        bare = picture.copy()
        for colour in self._other_floors():
            patches, _many = ndimage.label(picture == colour)
            room = ndimage.binary_erosion(patches > 0, np.ones((self.body.tall, self.body.wide), bool))
            bare[np.isin(patches, np.unique(patches[room & (patches > 0)]))] = self.ground
        # What runs over the floor from a thing is no part of that thing.
        bare[np.isin(picture, list(self.cut_off.runs_from))] = self.ground
        return bare

    def _known_in(self, squares: dict[Place, int], whole: Shape, picture: np.ndarray) -> list[dict[Place, int]]:
        """A thing with one of a kind she knows in it, parted into that one and the rest: a box that stands against its mark."""
        if whole in self.went_whole or whole in self.rules.pushed or whole in self.rules.carried:
            return []
        ends = {what for onto in self.ended_on for what in onto}
        known = self.rules.pushed | self.rules.carried.keys() | self.rules.changes_her.keys()
        for kind in (*self.rules.pushed, *self.rules.carried, *self.rules.taken, *self.rules.changes_her, *self.rules.entered, *self.rules.deadly, *self.rules.alive, *ends):
            if isinstance(kind, Shape) and len(kind.drawn) < len(whole.drawn) and kind.colours <= whole.colours:
                if kind not in self.lies_in_it:
                    self.lies_in_it[kind] = kind.told_apart(picture) if kind in known else kind.alone(picture)
                for at in self.lies_in_it[kind]:
                    own = kind.squares(at)
                    if own.keys() <= squares.keys():
                        rest = np.full(picture.shape, EDGE)
                        for place, colour in squares.items():
                            if place not in own:
                                rest[place] = colour
                        return [own, *whole_things(rest, EDGE)]
        for kind in (*self.rules.pushed, *self.rules.carried, *self.rules.taken):
            if not self._may_touch_one_like_it(kind):
                continue
            if len(kind.drawn) < len(whole.drawn) and len(whole.drawn) % len(kind.drawn) == 0 and (several := laid_out_in(squares, kind)):
                return several
            if kind in known and len(kind.drawn) < len(whole.drawn) and kind.colours < whole.colours:
                # Several of them side by side may lie against something else.
                for own in self._pieces_of(squares, kind.colours, picture.shape):
                    if len(own) % len(kind.drawn) == 0 and (several := laid_out_in(own, kind)):
                        rest = {place: colour for place, colour in squares.items() if place not in own}
                        return [*several, *self._pieces_of(rest, whole.colours, picture.shape)]
        return self._two_she_knows(squares, whole, picture) or self._that_stand_side_by_side(squares, whole)

    def _may_touch_one_like_it(self, kind: Shape) -> bool:
        """Where she goes from place to place, two of what is smaller than a place do not come to lie side by side."""
        look = self.body or self.last_look
        steps = [step for key in self.keys if (step := self.rules.step(key))]
        across = [min((abs(step[side]) for step in steps if step[side]), default=0) for side in (0, 1)]
        if look is None or look.tall > across[0] > 0 or look.wide > across[1] > 0:
            return True
        return kind.tall >= across[0] and kind.wide >= across[1]

    def _two_she_knows(self, squares: dict[Place, int], whole: Shape, picture: np.ndarray) -> list[dict[Place, int]]:
        """The whole parted into two that she has met each by itself, where it is just those: a gate against what opens it, of one colour
        with it."""
        met = self.rules.solid | self.rules.entered | self.rules.taken | self.rules.changes_her.keys()
        for _out, solid, _in, entered in self.as_she_looked.values():
            met |= solid | entered
        if whole in met:
            return []
        sizes = {len(kind.drawn) for kind in met}
        for kind in met:
            # What would be left has to be as large as one of them, or it is none of them.
            if len(whole.drawn) - len(kind.drawn) in sizes and kind.colours <= whole.colours:
                for at in kind.found(picture):
                    own = kind.squares(at)
                    if own.keys() <= squares.keys() and Shape.of(rest := {place: colour for place, colour in squares.items() if place not in own})[0] in met:
                        return [own, rest]
        return []

    @staticmethod
    def _pieces_of(squares: dict[Place, int], colours: frozenset[int], shape: tuple[int, ...]) -> list[dict[Place, int]]:
        """What of these squares is of those colours, each piece of it."""
        there = np.full(shape, EDGE)
        for place, colour in squares.items():
            if colour in colours:
                there[place] = colour
        return whole_things(there, EDGE)

    def _that_stand_side_by_side(self, squares: dict[Place, int], whole: Shape) -> list[dict[Place, int]]:
        """What is longer than a step of hers and is of several colours on one side of a line and of several others on the other, parted
        at that line: two figures that touch. Where several can be hers, two that touch may be of one colour each. Where she is herself longer than her step, that says nothing about how long a thing is."""
        steps = [step for key in self.keys if (step := self.rules.step(key))]
        look = self.body or self.last_look
        # What is known for wall or for floor is no part of a figure, and is of one colour.
        told = {colour for colour in (*self.rules.kept_out, *self.rules.let_in) if bool(self.rules.kept_out[colour]) != bool(self.rules.let_in[colour])}
        for side, long in enumerate((whole.tall, whole.wide)):
            one = min((abs(step[side]) for step in steps if step[side]), default=0)
            if not one or long <= one or look is None or (look.tall, look.wide)[side] > one:
                continue
            first = min(place[side] for place in squares)
            lines: dict[int, Counter[int]] = defaultdict(Counter)
            for place, colour in squares.items():
                lines[place[side]][colour] += 1
            alike = {}
            here, there, on_this = Counter[int](), Counter(squares.values()), 0
            for line in range(first + 1, first + long - SHORTEST + 1):
                here += (gone_by := lines[line - 1])
                there -= gone_by
                on_this += gone_by.total()
                beyond = len(squares) - on_this
                if line >= first + SHORTEST and min(on_this, beyond) >= SHORTEST ** 2 and (
                        self.chosen or min(len(here), len(there)) > 1 or any(len(part) == 1 and part.keys() <= told for part in (here, there))):
                    alike[line] = sum(min(here[colour] / on_this, there[colour] / beyond) for colour in here)
            if alike and alike[best := min(alike, key=lambda line: alike[line])] <= IN_COMMON:
                return [{place: colour for place, colour in squares.items() if (place[side] < best) == before} for before in (True, False)]
        return []

    def _came_out_from_under_her(self, kind: Shape, at: Place, after: np.ndarray) -> bool:
        """Whether it shows there now, and did not before the act, for what lay over it."""
        return kind != self.body and kind.shows(after, at) >= STILL_KNOWN > kind.shows(self.picture, at)

    def _without_her_own(self, at: Place | None = None, left: np.ndarray | None = None) -> None:
        """Her own thing is not one of the things on the ground, and what it stood on is taken for ground. What she lay over, and shows there
        in the picture as she has ``left`` it, is no part of her."""
        if self.body is None:
            return
        hers = set(self.body.squares(self.at if at is None else at))
        lies = [one for one in self.things if left is not None and self._came_out_from_under_her(*one, left)]
        hers -= {place for kind, where in lies for place in kind.squares(where)}
        self.things = [(shape, at) for shape, at in self.things if (shape, at) in lies or not hers & shape.squares(at).keys()]
        for place in hers:
            self.still[place] = self.ground

    def state(self, picture: np.ndarray) -> bytes:
        """The picture without what only counts, and with what came before it where that look alone does not say how things stand."""
        return self.under_one_look.name(self._look(picture))

    def _look(self, picture: np.ndarray) -> bytes:
        return bytes(np.where(self.counts, EDGE, picture).tobytes())

    def _picture_of(self, state: bytes) -> np.ndarray:
        """What is seen in a state."""
        return np.frombuffer(state[:self.picture.nbytes], self.picture.dtype).reshape(self.picture.shape)

    def _is_as_she_began(self, picture: np.ndarray, stage: int) -> bool:
        """Whether she looks as she did when a stage began: where she was then, if it is the same stage, and anywhere if it is another
        and she has looked otherwise since."""
        look = self.first_look
        if look is None or self.first is None:
            return False
        if stage == self.stage_seen:
            if look.shows(picture, self.first) < 1.0:
                return False
            at = self.first
        elif look == self.hers or len(places := look.found(picture)) != 1:
            return False
        else:
            at = places[0]
        if look != self.hers:
            self._is_now(look)
        self.at = at
        return True

    def _found(self, picture: np.ndarray, near: Place) -> bool:
        """Find her thing in the picture: whole, or, where something is drawn over a part of it, by the part that shows. What looked
        so before and is not where she was is another."""
        ways = self.hers.turned()
        for shape in ways:
            places = shape.found(picture)
            if places:
                others = set(shape.found(self.picture)) - {self.at} if len(places) > 1 else ()
                places = [at for at in places if at not in others] or places
                if all(at not in (near, self.at) and self._stood_all_along(shape, at, picture) for at in places):
                    continue
                self.at, self.body = min(places, key=lambda at: abs(at[0] - near[0]) + abs(at[1] - near[1])), shape
                return True
        inside = [(shape, at) for at in (near, self.at) for shape in ways
                  if min(at) >= 0 and at[0] + shape.tall <= picture.shape[0] and at[1] + shape.wide <= picture.shape[1]]
        if not inside:
            return False
        shows, at, shape = max(((shape.shows(picture, at), at, shape) for shape, at in inside), key=lambda one: one[0])
        # What is drawn over her hides her. Bare ground where a part of her should show is another look.
        gone = [picture[place] == self.ground for place, colour in shape.squares(at).items()
                if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1] and picture[place] != colour]
        if shows < STILL_KNOWN or sum(gone) > A_PART * len(shape.drawn):
            # Where she lies over other things they may show through her: what of her lies beside them tells, if it is enough.
            over = {place for kind, there in self.things for place in kind.squares(there)}
            beside = {place: colour for place, colour in self.hers.squares(near).items() if place not in over}
            if not A_PART * len(self.hers.drawn) <= len(beside) < len(self.hers.drawn) or not all(
                    0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1] and picture[place] == colour for place, colour in beside.items()):
                return False
            at, shape = near, self.hers
        self.at, self.body = at, shape
        return True

    def _stood_all_along(self, shape: Shape, at: Place, picture: np.ndarray) -> bool:
        """Whether there was as much to be seen of it at that place before the act. Of a stage that has just begun nothing is known."""
        return picture is not self.picture and picture.shape == self.picture.shape and shape.shows(self.picture, at) >= shape.shows(picture, at)

    def _wears_what_she_came_onto(self, was: Place, before: np.ndarray, after: np.ndarray) -> None:
        """What shows on her where she lies may be drawn over her, or lie there. What shows on her in the same way where she comes to next,
        and was not to be seen there before, is hers now: paint she went over, a hat she took up."""
        at, looked = self.at, self.hers
        rows, columns = after.shape
        shown = {(down, across): int(after[at[0] + down, at[1] + across]) for (down, across), _colour in looked.drawn if 0 <= at[0] + down < rows and 0 <= at[1] + across < columns}
        odd = frozenset((place, shown[place]) for place, colour in looked.drawn if place in shown and shown[place] != colour)
        if not odd or len(shown) < len(looked.drawn):
            self.on_her = None
            return
        look = Shape(tuple((place, shown[place]) for place, _colour in looked.drawn))
        own = looked.squares(was).keys()
        fresh = [(at[0] + down, at[1] + across) for (down, across), _colour in odd]
        lay_there = any(place not in own and before[place] == after[place] for place in fresh)
        if look not in self.as_she_looked and (self.on_her is None or self.on_her[0] != odd or self.on_her[1] == at or lay_there):
            self.on_her = odd, at, frozenset(kind for kind, there in self.things if looked.meets(at, kind, there))
            return
        by, self.on_her = self.on_her, None
        if by is not None and by[0] == odd:
            self.rules.changes_her.update(dict.fromkeys(by[2], look))
        self._is_now(look)
        logger.info("what she came onto is on her now: %s", sorted(look.colours))

    def _is_now(self, look: Shape) -> None:
        """She looks like this now. What kept her out and what let her in is known for each way she has looked. In a new one she goes
        by what let her in before, and tries again what kept her out."""
        rules = self.rules
        self.as_she_looked[self.hers] = rules.kept_out, rules.solid, rules.let_in, rules.entered
        anew: tuple[Counter[Any], set[Shape], Counter[Any], set[Shape]] = Counter(), set(), rules.let_in.copy(), set(rules.entered)
        rules.kept_out, rules.solid, rules.let_in, rules.entered = self.as_she_looked.pop(look, anew)
        self.came_onto_as[self.hers], self.came_onto = self.came_onto, self.came_onto_as.get(look, self.came_onto.copy())
        rules.stopped_after_all.clear()
        self.stopped.clear()
        if look.colours != self.hers.colours:
            # What did nothing to her as she was may do something to her as she is.
            self.been_as[self.hers.colours], self.been = self.been, self.been_as.get(look.colours, set())
        self.body = look
        rules.fears_as(look)

    def _but_for_her_figure(self, picture: np.ndarray) -> np.ndarray:
        """The picture with what lies under her where she is, if her ways go by her look and she shows there."""
        by_look = self.rules.by_look
        if not by_look.holds or by_look.now is None:
            return picture
        look, at = by_look.now
        if by_look.looks[look].shows(picture, at) < 1.0:
            return picture
        without = picture.copy()
        for place in by_look.looks[look].squares(at):
            without[place] = by_look.under.get(place, self.ground)
        return without

    def _which_buttons(self, picture: np.ndarray) -> None:
        """The buttons there are in the picture are keys of hers, each with where it is pressed."""
        self.where_pressed = {name: patch.middle for name, kind in self.buttons.items()
                              for patch in patches(picture, [kind[0]]) if patch.kind == kind}
        self.keys = (*(key for key in self.keys if key not in self.buttons), *self.where_pressed)

    def _how_she_looks(self, picture: np.ndarray, at: Place) -> tuple[int, ...]:
        """The colours of her own squares, to the smallest mark on her."""
        rows, columns = picture.shape
        return tuple(int(picture[place]) for place in sorted(self.hers.squares(at)) if 0 <= place[0] < rows and 0 <= place[1] < columns)

    def comes_as(self, drawn: np.ndarray) -> None:
        self.drawn_before, self.drawn_now = self.drawn_now, drawn

    def _what_can_be_done(self, picture: np.ndarray) -> list[tuple[int, Act]]:
        """Everything that can be done as things stand, each with how likely it is to do something: a key, a press on what has
        answered, on what has not been pressed, on what gave nothing, and on bare places all over the picture."""
        acts = [(0, Act(key)) for key in self.keys]
        if self.presses:
            pieces = self._to_be_pressed(picture)
            only = self.parts.those(picture, self.ground, A_THING * picture.size)
            acts += [(3, Act("press", patch.middle)) for patch in pieces if patch.middle in only]
            pieces = [patch for patch in pieces if patch.middle not in only]
            for patch in sorted(pieces, key=lambda one: -one.size):
                did = self.pressed.get(patch.kind) or self.pressed.get((patch.colour,)) or Counter()
                rank = 1 if sum(did.values()) > did["nothing"] else 3 if did else 2
                acts.append((3 if patch.colour == self.ground or patch.size > A_THING * picture.size else rank, Act("press", patch.middle)))
                gave = self.pressed.get(("end", patch.kind), Counter())
                acts += [(1 if sum(gave.values()) > gave["nothing"] else 3 if gave else 2, Act("press", end)) for end in self._ends_of(patch)]
            did = self.pressed.get(A_CELL) or Counter()
            acts += [(1 if sum(did.values()) > did["nothing"] else 3 if did else 2, Act("press", at)) for at in self._bare_cells(picture)]
            rows, columns = picture.shape
            apart = max(rows, columns) // BARE or 1
            all_over = [(down, across) for down in range(apart // 2, rows, apart) for across in range(apart // 2, columns, apart)]
            acts += [(4, Act("press", at)) for at in sorted(all_over, key=lambda at: _how_fine((at[0] - apart // 2) // apart, (at[1] - apart // 2) // apart))]
        return sorted(acts, key=lambda one: one[0])

    def _bare_cells(self, picture: np.ndarray) -> list[Place]:
        """The middles of the cells of the board that have nothing on them. A press may be on one of those as well as on what lies there."""
        if self.board is None or self.board.top + self.board.down * self.board.side > picture.shape[0] or (
                self.board.left + self.board.across * self.board.side > picture.shape[1]):
            return []
        cells, half = self.board.cells(picture), self.board.side // 2
        bare = (cells == self.ground).all(axis=(2, 3))
        return [(int(self.board.top + down * self.board.side + half), int(self.board.left + across * self.board.side + half)) for down, across in np.argwhere(bare)]

    def _ends_of(self, patch: Patch) -> list[Place]:
        """Where a press is on an end of it, if it is long: it may be another thing to press it there than in its middle."""
        tall, wide = patch.mask.shape
        if min(tall, wide) < 2 or max(tall, wide) < 2 * min(tall, wide) or patch.colour == self.ground or patch.size > A_THING * self.picture.size:
            return []
        down, across = patch.places
        along, in_by = (down, min(tall, wide) // 2) if tall > wide else (across, min(tall, wide) // 2)
        ends = []
        for far in (int(along.min()) + in_by, int(along.max()) - in_by):
            there = np.nonzero(along == far)[0]
            if len(there):
                at = there[len(there) // 2]
                ends.append((int(down[at]), int(across[at])))
        return ends

    def _to_be_pressed(self, picture: np.ndarray) -> list[Patch]:
        """The pieces a press may be on. What lies on something that answers as one is not pressed for itself."""
        wholes = self.as_one.those(picture, self.ground)
        return [patch for patch in patches(picture) if not self.counts[patch.middle] and not any(lies_in(patch, one) for one in wholes)]

    def _stands_in(self, picture: np.ndarray) -> set[int]:
        """The colours that lie right against her own thing, where it shows in one place, whichever way it is turned."""
        shows = [] if self.body is None else [(one, at) for one in (self.body, *self.body.turned()) for at in one.found(picture)]
        if not shows or len({at for _one, at in shows}) != 1:
            return set()
        own = shows[0][0].squares(shows[0][1]).keys()
        by = {(down + one, across + two) for down, across in own for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1))} - own
        return {int(picture[place]) for place in by if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1]}

    def _is_there(self, colour: int | None, picture: np.ndarray) -> bool:
        """Whether there is so much of a colour that she can stand on it."""
        return colour is not None and (picture == colour).sum() >= len(self.body.drawn if self.body else ())
