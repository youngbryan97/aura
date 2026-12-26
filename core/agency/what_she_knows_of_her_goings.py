"""What is read of her goings on a stage: what comes with her, what she does where she is, and what answers to it elsewhere."""
from __future__ import annotations

from dataclasses import dataclass, field

from core.agency.what_a_thing_comes_out_as import ComesOutAs
from core.agency.what_an_act_swings import Swings
from core.agency.what_answers_as_one import AnswersAsOne, PartsOfFigures
from core.agency.what_changed_elsewhere import ChangedElsewhere
from core.agency.what_comes_with_her import ComesWithHer
from core.agency.what_goes_by_the_clock import ByTheClock
from core.agency.what_goes_with_what import GoesWith
from core.agency.what_her_coming_turns import TurnsAsSheComes
from core.agency.what_her_walking_paints import Painting
from core.agency.what_is_in_hand import InHand
from core.agency.what_she_does_beside import DoesBeside
from core.agency.what_she_does_there import DoesThere

__all__ = ["KnowsWhatHerGoingsDo"]


@dataclass(kw_only=True)
class KnowsWhatHerGoingsDo:
    """The parts that each read one thing her goings can bring about."""

    #: Which thing has gone with which.
    goes_with: GoesWith = field(default_factory=GoesWith)
    in_hand: InHand = field(default_factory=InHand)
    does_there: DoesThere = field(default_factory=DoesThere)
    does_beside: DoesBeside = field(default_factory=DoesBeside)
    comes_out: ComesOutAs = field(default_factory=ComesOutAs)
    painting: Painting = field(default_factory=Painting)
    coming: TurnsAsSheComes = field(default_factory=TurnsAsSheComes)
    with_her: ComesWithHer = field(default_factory=ComesWithHer)
    as_one: AnswersAsOne = field(default_factory=AnswersAsOne)
    parts: PartsOfFigures = field(default_factory=PartsOfFigures)
    clock: ByTheClock = field(default_factory=ByTheClock)
    changed_elsewhere: ChangedElsewhere = field(default_factory=ChangedElsewhere)
    swings: Swings = field(default_factory=Swings)
