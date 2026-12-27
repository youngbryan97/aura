"""What is read of her presses on a stage, each way that a press can work in a part of its own.

Each part watches every press and speaks up only where what came of it was of its kind.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.agency.several_under_one_look import SeveralUnderOneLook
from core.agency.what_a_press_carries_round import CarryingRound
from core.agency.what_a_press_clears import Clearing
from core.agency.what_a_press_is_known_to_do import KnownPresses
from core.agency.what_a_press_leaps_to import Leaping
from core.agency.what_a_press_sends import Sending
from core.agency.what_a_press_writes import Writing
from core.agency.what_comes_after_what import ComesNext
from core.agency.what_each_place_is_to_show import EachPlace
from core.agency.what_fills_a_hollow import Filling
from core.agency.what_goes_round_at_a_press import GoingRound
from core.agency.what_goes_where_she_presses import Pressing
from core.agency.what_grows_and_shrinks import Growing
from core.agency.what_is_cut_off import CutOff
from core.agency.what_is_to_be_copied import Copying
from core.agency.what_is_to_be_joined import Joining
from core.agency.what_is_to_match import Matching
from core.agency.what_presses_turn import Turning
from core.agency.what_the_picture_shows import Shown
from core.agency.where_two_parts_differ import Differing

__all__ = ["KnowsWhatPressesDo"]


@dataclass(kw_only=True)
class KnowsWhatPressesDo:
    """The parts that each read one way a press can work."""

    pressing: Pressing = field(default_factory=Pressing)
    turning: Turning = field(default_factory=Turning)
    carrying_round: CarryingRound = field(default_factory=CarryingRound)
    filling: Filling = field(default_factory=Filling)
    matching: Matching = field(default_factory=Matching)
    writing: Writing = field(default_factory=Writing)
    growing: Growing = field(default_factory=Growing)
    going_round: GoingRound = field(default_factory=GoingRound)
    cut_off: CutOff = field(default_factory=CutOff)
    leaping: Leaping = field(default_factory=Leaping)
    differing: Differing = field(default_factory=Differing)
    each_place: EachPlace = field(default_factory=EachPlace)
    known: KnownPresses = field(default_factory=KnownPresses)
    comes_next: ComesNext = field(default_factory=ComesNext)
    under_one_look: SeveralUnderOneLook = field(default_factory=SeveralUnderOneLook)
    joining: Joining = field(default_factory=Joining)
    clearing: Clearing = field(default_factory=Clearing)
    shown: Shown = field(default_factory=Shown)
    copying: Copying = field(default_factory=Copying)
    sending: Sending = field(default_factory=Sending)
