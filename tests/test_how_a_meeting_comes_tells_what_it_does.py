"""What meeting a thing does can turn on how it is met: from above or beside it, ahead of its going or behind it, and
which of the two closed the gap (core/agency/how_a_meeting_comes.py). Her record of meetings is split by that where it
splits, and a meeting she imagines is judged by how it would come.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.agency.how_a_meeting_comes as how
from core.agency.how_a_meeting_comes import (
    ABOVE,
    AHEAD,
    BEHIND,
    BELOW,
    BESIDE,
    IT_CAME,
    SHE_CAME,
    Approaches,
    how_it_met,
)
from core.agency.imagining_ahead import best_plan
from core.agency.meeting_by_what_she_is import BAD, GOOD, MeetingByWhatSheIs
from core.agency.what_meeting_things_does import AVOID, MEET, WhatMeetingDoes

pytestmark = pytest.mark.unit


def test_coming_down_onto_a_thing_meets_it_from_above_and_she_closed_the_gap():
    terms = how_it_met((50.0, 40.0), (16.0, 16.0), (0.0, 240.0), (52.0, 58.0), (20.0, 14.0), (-30.0, 0.0))
    assert ABOVE in terms and SHE_CAME in terms and BESIDE not in terms


def test_the_side_met_is_the_way_the_boxes_touch_last_not_the_way_she_stands_furthest_out():
    """Off to one side and a little above, coming down while it runs under her: the gap across closes first, so the
    boxes touch from above, though she stands further out across than up."""
    terms = how_it_met((14.8, 34.0), (16.0, 16.0), (0.0, 80.0), (40.0, 52.0), (20.0, 14.0), (-240.0, 0.0))
    assert ABOVE in terms


def test_walking_into_what_walks_at_her_meets_it_beside_and_ahead_of_its_going():
    terms = how_it_met((30.0, 60.0), (16.0, 16.0), (150.0, 0.0), (49.0, 61.0), (20.0, 14.0), (-40.0, 0.0))
    assert BESIDE in terms and AHEAD in terms and SHE_CAME in terms
    standing = how_it_met((30.0, 60.0), (16.0, 16.0), (0.0, 0.0), (49.0, 61.0), (20.0, 14.0), (-40.0, 0.0))
    assert IT_CAME in standing


def test_catching_a_thing_up_meets_it_from_behind():
    terms = how_it_met((30.0, 60.0), (16.0, 16.0), (150.0, 0.0), (49.0, 60.0), (20.0, 14.0), (60.0, 0.0))
    assert BEHIND in terms and SHE_CAME in terms


def test_told_together_a_meeting_has_no_terms_of_how_it_came(monkeypatch):
    monkeypatch.setattr(how, "TOLD_APART", False)
    assert how_it_met((50.0, 40.0), (16.0, 16.0), (0.0, 240.0), (52.0, 58.0), (20.0, 14.0), (-30.0, 0.0)) == frozenset()


class _Thing:
    def __init__(self, number, kind, x, y, vx, vy, w=16.0, h=16.0):
        self.number, self.kind, self.x, self.y, self.vx, self.vy, self.w, self.h = number, kind, x, y, vx, vy, w, h
        self.moved = True

    def box(self):
        return (self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2)


def test_a_meeting_is_told_from_the_last_picture_the_two_were_apart():
    approaches = Approaches()
    her = _Thing(1, 0, 50.0, 40.0, 0.0, 240.0)
    walker = _Thing(2, 5, 52.0, 58.0, -30.0, 0.0, w=20.0, h=14.0)
    approaches.saw(her, [her, walker])
    # Overlapping now, and both going otherwise: what it came as is kept.
    her.y, her.vy = 49.0, -100.0
    walker.vx = 30.0
    approaches.saw(her, [her, walker])
    assert ABOVE in approaches.terms(2) and SHE_CAME in approaches.terms(2)


def test_a_thing_far_from_her_is_not_kept():
    approaches = Approaches()
    her = _Thing(1, 0, 50.0, 40.0, 0.0, 0.0)
    approaches.saw(her, [her, _Thing(2, 5, 150.0, 40.0, -30.0, 0.0)])
    assert approaches.terms(2) == frozenset()


def _met(record, kind, terms, better, times):
    for _ in range(times):
        record.settled(kind, frozenset(terms), better)


def test_a_kind_beaten_from_above_and_costly_beside_is_kept_clear_of_until_a_meeting_says_how():
    record = MeetingByWhatSheIs()
    _met(record, 3, {ABOVE, SHE_CAME}, 1.0, 3)
    _met(record, 3, {BESIDE, SHE_CAME, AHEAD}, -1.0, 4)
    assert record.split(3) == (ABOVE, True)
    assert record.split_by_how_met(3)
    assert record.stance(3, frozenset()) == BAD
    assert record.stance(3, frozenset({ABOVE})) == GOOD
    assert record.stance(3, frozenset({BESIDE})) == BAD


def test_where_two_terms_split_a_kind_the_one_more_meetings_agree_with_is_taken():
    record = MeetingByWhatSheIs()
    _met(record, 4, {BEHIND, "after 9"}, 1.0, 2)
    _met(record, 4, {BEHIND}, 1.0, 2)
    _met(record, 4, {AHEAD}, -1.0, 3)
    assert record.split(4) == (BEHIND, True)


def test_a_term_of_what_she_is_still_splits_a_kind_as_it_holds_of_her_now():
    record = MeetingByWhatSheIs()
    _met(record, 6, {"like her"}, 1.0, 3)
    _met(record, 6, set(), -1.0, 3)
    assert record.stance(6, frozenset({"like her"})) == GOOD
    assert record.stance(6, frozenset()) == BAD
    assert not record.split_by_how_met(6)


class _Hers:
    def __init__(self, mine):
        self.mine, self.number, self.kind, self.makes = mine, mine.number, mine.kind, {}

    def thing(self, _moves):
        return self.mine


class _Moves:
    shape = (100, 200)

    def __init__(self, *things):
        self.things = {t.number: t for t in things}
        self.last_box = {}


def test_a_thing_gone_as_she_lands_on_it_is_a_meeting_from_above():
    meeting = WhatMeetingDoes()
    her = _Thing(1, 0, 50.0, 40.0, 0.0, 240.0)
    walker = _Thing(2, 5, 52.0, 58.0, -30.0, 0.0, w=20.0, h=14.0)
    hers = _Hers(her)
    meeting.saw(_Moves(her, walker), hers, [], 0.0, None)
    her.y = 46.0
    moves = _Moves(her)
    moves.last_box[2] = walker.box()
    meeting.saw(moves, hers, [{"what": "gone", "thing": 2, "kind": 5, "x": 52.0, "y": 58.0}], 0.03, None)
    [met] = [event for event in meeting._open if event["kind"] == 5]
    assert met["what"] == "touched" and ABOVE in met["terms"] and SHE_CAME in met["terms"]


def test_a_thing_walked_into_is_a_meeting_beside_it():
    meeting = WhatMeetingDoes()
    her = _Thing(1, 0, 30.0, 60.0, 150.0, 0.0)
    walker = _Thing(2, 5, 49.0, 61.0, -40.0, 0.0, w=20.0, h=14.0)
    hers = _Hers(her)
    meeting.saw(_Moves(her, walker), hers, [], 0.0, None)
    her.x, walker.x = 34.0, 47.0
    meeting.saw(_Moves(her, walker), hers, [], 0.03, None)
    [met] = [event for event in meeting._open if event["kind"] == 5]
    assert met["what"] == "touched" and BESIDE in met["terms"] and AHEAD in met["terms"]


class _Seen(SimpleNamespace):
    def where_at(self, after):
        return self.x + self.vx * after, self.y + self.vy * after


def _jump(after):
    return 0.0, -max(0.0, 400.0 * after - 500.0 * after * after) if after < 0.8 else 0.0


def _choosing(walker, split):
    mine = _Seen(number=0, kind=0, x=200.0, y=280.0, w=30.0, h=20.0, vx=0.0, vy=0.0, moved=False)

    def met_as(kind, terms):
        return MEET if ABOVE in terms else AVOID

    meeting = SimpleNamespace(split_by_a_term=lambda kind: split, stance_of_a_meeting=met_as)
    return SimpleNamespace(
        mine=mine, ways={"left": (-60.0, 0.0), "right": (60.0, 0.0)}, moves=SimpleNamespace(shape=(300, 400)),
        others=lambda: [walker], stance=lambda thing: AVOID, physics=None, caution=1.0, response_s=0.0,
        lifts=["up"], press_paths=lambda key: _jump if key == "up" else None, rest=(0.0, 0.0), barred=None,
        meeting=meeting)


def test_she_imagines_coming_down_on_what_is_beaten_from_above():
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-150.0, vy=0.0, moved=True)
    imagined = best_plan(_choosing(walker, split=True), "", (None, None))
    assert imagined.decides and imagined.gets == 1 and imagined.costs == 0 and imagined.plan.presses


def test_where_how_it_is_met_says_nothing_she_jumps_clear_of_it():
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-150.0, vy=0.0, moved=True)
    imagined = best_plan(_choosing(walker, split=False), "", (None, None))
    assert imagined.decides and imagined.gets == 0 and imagined.costs == 0


def test_a_few_gains_counted_to_the_wrong_meeting_do_not_hide_a_split_the_rest_show():
    """A score that changed while two things were met is laid on both. Among thirty-five meetings, one loss counted
    from above and two gains counted beside still leave above paying and beside costing, beyond chance."""
    record = MeetingByWhatSheIs()
    _met(record, 4, {ABOVE}, 1.0, 3)
    _met(record, 4, {ABOVE}, -1.0, 1)
    _met(record, 4, {BESIDE}, 1.0, 2)
    _met(record, 4, {BESIDE}, -1.0, 29)
    assert record.split(4) == (ABOVE, True)


def test_a_split_no_wider_than_chance_gives_is_no_split():
    record = MeetingByWhatSheIs()
    _met(record, 5, {ABOVE}, 1.0, 2)
    _met(record, 5, {ABOVE}, -1.0, 1)
    _met(record, 5, {BESIDE}, 1.0, 2)
    _met(record, 5, {BESIDE}, -1.0, 3)
    assert record.split(5) is None


def test_the_plan_keeps_what_its_way_meets_and_whose_way_she_stands_in():
    """Standing still, the walker comes onto her from the side and costs; the way she chose comes down on it."""
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-150.0, vy=0.0, moved=True)
    imagined = best_plan(_choosing(walker, split=True), "", (None, None))
    [met] = imagined.crossings
    assert met.number == 3 and met.comes_to == "gain" and ABOVE in met.how
    [stood_in] = imagined.in_its_way
    assert stood_in.comes_to == "cost" and BESIDE in stood_in.how and IT_CAME in stood_in.how
    assert stood_in.after_s < met.after_s


def test_a_way_that_meets_nothing_keeps_nothing():
    far = _Seen(number=4, kind=4, x=20.0, y=20.0, w=10.0, h=10.0, vx=0.0, vy=0.0, moved=False)
    imagined = best_plan(_choosing(far, split=False), "", (None, None))
    assert imagined.crossings == () and imagined.in_its_way == ()


def _two_things(first, then, *, split):
    """Her, a thing worth getting (kind 5) and a thing (kind 7) that pays only met after one of kind 5."""
    mine = _Seen(number=0, kind=0, x=200.0, y=280.0, w=30.0, h=20.0, vx=0.0, vy=0.0, moved=False)
    things = [_Seen(number=n, kind=kind, x=x, y=280.0, w=16.0 if kind == 5 else 20.0, h=20.0, vx=0.0, vy=0.0,
                    moved=False) for n, (kind, x) in enumerate((first, then), start=1)]

    def met_as(kind, terms):
        return MEET if kind == 5 or "after 5" in terms else AVOID

    meeting = SimpleNamespace(split_by_a_term=lambda kind: split and kind == 7, stance_of_a_meeting=met_as)
    return SimpleNamespace(
        mine=mine, ways={"left": (-200.0, 0.0), "right": (200.0, 0.0)}, moves=SimpleNamespace(shape=(300, 400)),
        others=lambda: things, stance=lambda thing: MEET if thing.kind == 5 else AVOID, physics=None, caution=1.0,
        response_s=0.0, lifts=[], press_paths=lambda key: None, rest=(0.0, 0.0), barred=None, meeting=meeting)


def test_a_thing_that_pays_after_another_is_gone_for_by_way_of_the_other():
    imagined = best_plan(_two_things((5, 260.0), (7, 330.0), split=True), "", (None, None))
    assert imagined.plan.first == "right" and imagined.gets == 2 and imagined.costs == 0
    assert [crossing.comes_to for crossing in imagined.crossings] == ["gain", "gain"]


def test_met_first_the_thing_that_pays_only_after_another_costs():
    imagined = best_plan(_two_things((7, 260.0), (5, 330.0), split=True), "", (None, None))
    assert imagined.costs == 0 and imagined.gets == 0


def test_where_order_says_nothing_the_second_thing_is_kept_clear_of():
    imagined = best_plan(_two_things((5, 260.0), (7, 330.0), split=False), "", (None, None))
    assert imagined.gets == 1 and imagined.costs == 0


def test_a_stance_something_else_of_hers_set_is_not_judged_meeting_by_meeting():
    """A tell shown or a reach that cost her keeps a thing clear whatever the record says of meeting it from above."""
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-150.0, vy=0.0, moved=True)
    choosing = _choosing(walker, split=True)
    choosing.meeting.stance = lambda kind: MEET
    imagined = best_plan(choosing, "", (None, None))
    assert imagined.gets == 0 and imagined.costs == 0
    choosing.meeting.stance = lambda kind: AVOID
    imagined = best_plan(choosing, "", (None, None))
    assert imagined.gets == 1


def test_the_side_that_pays_is_a_place_to_go():
    from core.agency.how_a_meeting_comes import where_to_meet_it

    walker = ((100.0, 200.0), (24.0, 18.0), (-60.0, 0.0))
    her = ((40.0, 202.0), (20.0, 20.0))
    assert where_to_meet_it(ABOVE, *walker, *her) == (100.0, 181.0)
    assert where_to_meet_it(BEHIND, *walker, *her) == (122.0, 200.0)
    assert where_to_meet_it(AHEAD, *walker, *her) == (78.0, 200.0)
    assert where_to_meet_it(BESIDE, *walker, *her) == (78.0, 200.0)
    assert where_to_meet_it(SHE_CAME, *walker, *her) is None
    assert where_to_meet_it(BEHIND, (100.0, 200.0), (24.0, 18.0), (0.0, 0.0), *her) is None


def test_only_a_side_with_the_gains_on_it_is_one_to_go_to():
    meeting = WhatMeetingDoes()
    _met(meeting.by_what_she_is, 3, {ABOVE}, 1.0, 3)
    _met(meeting.by_what_she_is, 3, {BESIDE}, -1.0, 3)
    _met(meeting.by_what_she_is, 4, {BESIDE}, -1.0, 3)
    _met(meeting.by_what_she_is, 4, {BELOW}, 1.0, 1)
    _met(meeting.by_what_she_is, 4, {ABOVE}, 1.0, 2)
    assert meeting.side_that_pays(3) == ABOVE
    assert meeting.side_that_pays(4) is None


def test_she_goes_to_the_side_that_pays_only_of_what_her_record_alone_keeps_her_from():
    from core.agency.choosing_where_to_be import _Choosing as ChoosingWhereToBe

    meeting = WhatMeetingDoes()
    _met(meeting.by_what_she_is, 3, {ABOVE}, 1.0, 3)
    _met(meeting.by_what_she_is, 3, {BESIDE}, -1.0, 3)
    walker = _Seen(number=1, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-60.0, vy=0.0, moved=True)
    chooser = SimpleNamespace(meeting=meeting, reach=None, signs=None, at=None,
                              stance=lambda thing: meeting.stance(thing.kind))
    chooser.judged_by_its_meetings = lambda thing: ChoosingWhereToBe.judged_by_its_meetings(chooser, thing)
    assert ChoosingWhereToBe._side_that_pays(chooser, walker, AVOID) == ABOVE
    # Its reach has cost her from a distance: nothing about it is to be gone to, from any side.
    chooser.reach = SimpleNamespace(reach=lambda kind: 40.0)
    assert ChoosingWhereToBe._side_that_pays(chooser, walker, AVOID) is None
    # Something else of hers keeps her from it (a request, a tell): the record's side is not hers to go to.
    chooser.reach = None
    chooser.stance = lambda thing: AVOID
    meeting_says = meeting.stance
    meeting.stance = lambda kind, **_: MEET
    assert ChoosingWhereToBe._side_that_pays(chooser, walker, AVOID) is None
    meeting.stance = meeting_says


def test_kinds_that_look_alike_are_counted_together_for_what_splits_them():
    """A walker facing left and one facing right are two kinds to the picture and one thing to meet: three meetings of
    each split nothing alone, and six together do."""
    meeting = WhatMeetingDoes()
    meeting._looks = {6: ((138, 74, 32), 432.0), 7: ((140, 76, 30), 432.0), 9: ((40, 200, 60), 432.0)}
    record = meeting.by_what_she_is
    _met(record, 6, {ABOVE}, 1.0, 2)
    _met(record, 6, {BESIDE}, -1.0, 1)
    _met(record, 7, {ABOVE}, 1.0, 1)
    _met(record, 7, {BESIDE}, -1.0, 2)
    assert record.split(6) == (ABOVE, True) and record.split(7) == (ABOVE, True)
    _met(record, 9, {ABOVE}, 1.0, 1)
    _met(record, 9, {BESIDE}, -1.0, 1)
    assert record.split(9) is None
    alone = MeetingByWhatSheIs()
    alone.meetings.update({kind: list(rows) for kind, rows in record.meetings.items()})
    assert alone.split(6) is None and alone.split(7) is None


def test_above_is_against_the_pull_she_measured():
    from core.agency.how_a_meeting_comes import down_by_the_pull, how_it_met

    sideways = SimpleNamespace(gravity=lambda kind: (-900.0, 0.0))
    assert down_by_the_pull(sideways, 0) == (-1.0, 0.0)
    assert down_by_the_pull(SimpleNamespace(gravity=lambda kind: (0.0, 0.0)), 0) == (0.0, 1.0)
    assert down_by_the_pull(None, 0) == (0.0, 1.0)
    # Pulled to the left, she falls leftwards onto a thing from its right: from above it, as that world goes.
    terms = how_it_met((140.0, 100.0), (20.0, 20.0), (-300.0, 0.0), (100.0, 100.0), (24.0, 24.0), (0.0, 0.0),
                       down=down_by_the_pull(sideways, 0))
    assert ABOVE in terms
