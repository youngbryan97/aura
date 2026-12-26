"""How pieces go together at their joints, places a thing fits, what a press clears away, what an act swings elsewhere, and what goes with what."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.how_places_follow import Following, in_line
from core.agency.how_they_go_together import how_they_go_together, that_can_be_joined
from core.agency.like_parts_that_meet import ways_to_meet
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_a_press_clears import Clearing, Rule, after
from core.agency.what_an_act_swings import INTO, LAID, ONTO, Swings
from core.agency.what_changed_elsewhere import ChangedElsewhere
from core.agency.what_goes_with_what import GoesWith
from core.agency.where_it_fits import ways_to_fit
from core.perception.a_picture_that_waits import patches

pytestmark = pytest.mark.unit


def _shape(*rows):
    """A thing drawn in digits, a dot being nothing of it."""
    return Shape(tuple(((down, across), int(colour)) for down, row in enumerate(rows) for across, colour in enumerate(row) if colour != "."))


def _picture(*rows):
    return np.array([[int(one) for one in row] for row in rows])


# Pieces and their joints

def test_like_parts_are_laid_over_one_another():
    left, right = _shape("5555", "5552"), _shape("7777", "2777")
    ways = ways_to_meet(left, [(right, (4, 10))])
    best = ways[0]
    assert best.met == 1.0 and best.over == 0
    assert {place for place, colour in best.shape.squares(best.at).items() if colour == 2} == {(5, 10)}


def test_things_with_no_colour_in_common_but_what_they_are_made_of_have_nothing_to_meet_by():
    assert ways_to_meet(_shape("555", "555"), [(_shape("555", "557"), (0, 0))]) == []


def test_a_place_her_steps_do_not_come_to_is_left_out():
    left, right = _shape("5555", "5552"), _shape("7777", "2777")
    assert ways_to_meet(left, [(right, (4, 10))], reach=((0, 0), (1, 1)))
    assert all(way.at[1] % 3 == 0 for way in ways_to_meet(left, [(right, (4, 10))], reach=((0, 0), (1, 3))))


def test_three_pieces_go_together_so_that_no_joint_is_left_over():
    one, two, three = _shape("5552"), _shape("2773"), _shape("3666")
    pieces = [(one, (0, 0)), (two, (4, 0)), (three, (8, 0))]
    assert that_can_be_joined(pieces) == [0, 1, 2]
    laid = how_they_go_together(pieces, (12, 12), (1, 1), turns=False)
    assert laid is not None
    joints = {}
    for shape, at in laid:
        for place, colour in shape.squares(at).items():
            if colour in (2, 3):
                joints.setdefault(colour, []).append(place)
    assert all(len(met) == 2 and met[0] == met[1] for met in joints.values())


def test_a_piece_with_no_joint_stays_where_it_is():
    pieces = [(_shape("5552"), (0, 0)), (_shape("2777"), (4, 0)), (_shape("888"), (9, 9))]
    laid = how_they_go_together(pieces, (12, 12), (1, 1), turns=False)
    assert laid is not None and laid[2] == pieces[2]


def test_one_piece_alone_goes_together_with_nothing():
    assert how_they_go_together([(_shape("5552"), (0, 0))], (12, 12), (1, 1), turns=False) is None


# Places a thing fits

def test_a_thing_fits_the_hollow_cut_like_it():
    key = _shape("66", "6.")
    lock = _shape("9999", "9..9", "9.99", "9999")
    ways = ways_to_fit(key, [(lock, (3, 3))])
    assert (ways[0].shape, ways[0].at, ways[0].met) == (key, (4, 4), 1.0)


def test_an_outline_as_large_in_its_colour_is_a_place_for_it_and_one_of_another_colour_is_none():
    block = _shape("6666", "6666", "6666", "6666")
    ring, other = (_shape(one * 4, f"{one}..{one}", f"{one}..{one}", one * 4) for one in "67")
    assert [(way.at, way.over) for way in ways_to_fit(block, [(ring, (2, 5)), (other, (8, 8))])] == [((2, 5), 0)]


# What a press clears

BOARD = _picture("1123", "1223", "3213")


@pytest.mark.parametrize("rule, board", [
    (Rule("tile"), ("0123", "1223", "3213")),
    (Rule("group"), ("0023", "0223", "3213")),
    (Rule("kind"), ("0023", "0223", "3203")),
    (Rule("row"), ("0000", "1223", "3213")),
    (Rule("column"), ("0123", "0223", "0213")),
    (Rule("group", "down"), ("0023", "0223", "3213")),
    (Rule("row", "up"), ("1223", "3213", "0000")),
])
def test_what_is_left_of_a_board_after_a_press(rule, board):
    assert (after(BOARD, (0, 0), rule, 1) == _picture(*board)).all()


def test_bare_columns_close_up_where_that_is_the_rule_and_stay_bare_where_it_is_not():
    board = _picture("1230", "1230")
    assert (after(board, (0, 1), Rule("group", "down", True), 1) == _picture("1300", "1300")).all()
    assert (after(board, (0, 1), Rule("group", "down"), 1) == _picture("1030", "1030")).all()


def test_too_small_a_group_does_not_go():
    assert (after(BOARD, (2, 0), Rule("group"), 2) == BOARD).all()


def _drawn(board):
    """A board drawn at three squares a tile with one between, on a ground of 0."""
    picture = np.zeros((board.shape[0] * 4 + 5, board.shape[1] * 4 + 5), int)
    for at in np.ndindex(board.shape):
        picture[3 + at[0] * 4:6 + at[0] * 4, 3 + at[1] * 4:6 + at[1] * 4] = board[at] and board[at] + 3
    return picture


def _middle(tile):
    return 4 + tile[0] * 4, 4 + tile[1] * 4


def test_from_two_presses_she_has_the_rule_and_then_the_way_to_clear_the_board():
    rule, clearing = Rule("group", "down"), Clearing()
    board = _picture("1122", "1122", "2211", "2211")
    nothing = np.zeros(_drawn(board).shape, bool)
    for tile in ((0, 0), (0, 3)):
        then = after(board, tile, rule, 2)
        assert clearing.pressed(_middle(tile), _drawn(board), _drawn(then), nothing, 0) is False
        board = then
    assert clearing.rule is not None and clearing.rule.goes == "group"
    presses = clearing.next(_drawn(board), 0)
    assert presses
    for down, across in presses:
        board = after(board, ((down - 3) // 4, (across - 3) // 4), rule, 2)
    assert not board.any()


# What an act swings somewhere else

def test_a_lever_that_swung_a_bridge_one_way_is_taken_to_swing_it_back():
    was, now, swings = _picture("0000", "0550"), _picture("0000", "0660"), Swings()
    lever = ("space", (0, 0))
    swings.saw([[(1, 1), (1, 2)]], was, now, lever, [7])
    assert swings.now(now) == (1,) and swings.after((1,), lever) == (0,) and swings.after((0,), lever) == (1,)
    assert (swings.drawn(now, (0,), (1,)) == was).all() and swings.kinds == {("space", 7)}


def test_what_runs_against_a_wall_swings_it_no_further_than_it_was_seen_to():
    was, now, swings = _picture("0550"), _picture("0660"), Swings()
    swings.saw([[(0, 1), (0, 2)]], was, now, (INTO, (0, 0)), [])
    assert swings.after((1,), (INTO, (0, 0))) == (1,)


def test_a_box_laid_on_a_plate_is_taken_to_do_what_she_does_there():
    was, now, swings = _picture("0550"), _picture("0660"), Swings()
    swings.saw([[(0, 1), (0, 2)]], was, now, (ONTO, (3, 3)), [])
    assert swings.after((0,), (LAID, (3, 3))) == (1,)
    swings.saw([], was, was, (LAID, (3, 3)), [])
    assert swings.after((0,), (LAID, (3, 3))) == (0,)


def test_what_changes_without_her_is_nobodys_doing():
    was, now, swings = _picture("0550"), _picture("0660"), Swings()
    swings.saw([[(0, 1), (0, 2)]], was, now, None, [])
    swings.saw([[(0, 1), (0, 2)]], was, now, ("space", (0, 0)), [7])
    assert swings.pieces == [] and swings.kinds == set()


# What changed away from her

def test_a_door_that_opened_is_news_until_she_has_been_there():
    before, elsewhere = np.zeros((20, 20), int), ChangedElsewhere()
    before[8:12, 8:12] = 5
    now, body = before.copy(), _shape("99", "99")
    now[8:12, 8:12] = 0
    nothing = np.zeros(before.shape, bool)
    assert len(elsewhere.saw(before, now, [], nothing, set(), body, 0)) == 1 and len(elsewhere.news) == 1
    elsewhere.been_at([(9, 9)])
    assert elsewhere.news == []
    elsewhere.saw(now, before, [], nothing, set(), body, 0)
    assert elsewhere.news == []


def test_a_bar_that_runs_down_is_no_news():
    before, elsewhere = np.zeros((20, 20), int), ChangedElsewhere()
    before[19, 2:18] = 7
    now = before.copy()
    now[19, 17] = 0
    assert elsewhere.saw(before, now, [], np.zeros(before.shape, bool), set(), _shape("99", "99"), 0) == []


# What goes with what

def test_what_two_that_went_had_in_common_tells_where_the_next_one_goes():
    picture = np.zeros((20, 20), int)
    picture[2:4, 2:4], picture[2:4, 12:14] = 5, 6
    picture[12:16, 2:6], picture[12:16, 12:16] = 5, 6
    picture[13:15, 3:5] = picture[13:15, 13:15] = 0
    small_red, small_blue, ring_red, ring_blue = (next(one for one in patches(picture) if one.colour == colour and (one.mask.shape[0] == size))
                                                  for size in (2, 4) for colour in (5, 6))
    gone = picture.copy()
    gone[2:4, 2:4] = 0
    goes = GoesWith()
    goes.tried(small_red, ring_red, picture, gone)
    nothing = np.zeros(picture.shape, bool)
    assert goes.next(gone, small_blue, 0, nothing, set()) == ring_blue.middle
    assert goes.next(gone, None, 0, nothing, set()) == small_blue.middle


def test_nothing_is_known_to_go_together_before_anything_has():
    assert GoesWith().next(np.zeros((4, 4), int), None, 0, np.zeros((4, 4), bool), set()) is None


# Places in the order they are come to

def test_places_in_one_row_of_a_frame_are_in_line():
    picture = np.zeros((12, 24), int)
    picture[1:11, 1:20] = 4
    picture[2:10, 2:19] = 0
    drawn = [one for one in patches(picture) if one.colour]
    assert in_line((5, 5), [(5, 10)], drawn, 0) and not in_line((5, 5), [(8, 10)], drawn, 0) and not in_line((5, 22), [(5, 10)], drawn, 0)


def test_a_frame_is_gone_through_row_by_row():
    picture = np.zeros((12, 24), int)
    picture[1:11, 1:20] = 4
    picture[2:10, 2:19] = 0
    drawn = [one for one in patches(picture) if one.colour]
    places = [(8, 5), (4, 12), (4, 5)]
    assert Following.of(places, drawn, 0).order() == [(4, 5), (4, 12), (8, 5)]
