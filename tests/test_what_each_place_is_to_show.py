"""Places that a press turns, and what the picture says each is to show."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.places_a_press_turns import PlacesThatTurn
from core.agency.what_each_place_is_to_show import EachPlace, _settings
from tests.fixtures.worlds_that_wait_the_twenty_third import TWENTY_THIRD

GROUND, BARE, RED, BLUE, GREEN, AGAINST = 0, 13, 11, 6, 12, 8


def _tile(picture, row, column, colour, dot=None):
    picture[2 + 6 * row:6 + 6 * row, 2 + 6 * column:6 + 6 * column] = colour
    if dot is not None:
        picture[3 + 6 * row, 3 + 6 * column] = dot


def _board(tiles, tall=40, wide=40):
    """A picture with tiles of four squares by four: by row and column, the colour, or the colour and that of a dot on it."""
    picture = np.full((tall, wide), GROUND, np.int16)
    for (row, column), one in tiles.items():
        _tile(picture, row, column, *(one if isinstance(one, tuple) else (one,)))
    return picture


def _at(row, column):
    return 4 + 6 * row, 4 + 6 * column


def _press(each, at, before, after):
    each.pressed(at, before, after, np.zeros(before.shape, bool), GROUND)


def _turned_round(each, others, place=(5, 0)):
    """One bare place turned to red, to blue, and to red again."""
    for was, now in ((BARE, RED), (RED, BLUE), (BLUE, RED)):
        _press(each, _at(*place), _board({**others, place: was}), _board({**others, place: now}))


def test_a_place_turned_all_the_way_round_tells_what_it_can_show():
    places = PlacesThatTurn()
    for was, now in ((BARE, RED), (RED, BLUE), (BLUE, RED)):
        places.pressed(_at(1, 1), _board({(1, 1): was, (1, 2): BARE}), _board({(1, 1): now, (1, 2): BARE}), np.zeros((40, 40), bool), GROUND)
    assert places.round_from(0) == [0, 1, 2] and places.how_often(0, 2) == 2 and places.how_often(1, 0) is None
    assert places.begins == {0} and not places.otherwise
    assert [len(one) for one in places.sets(_board({(1, 1): RED, (1, 2): BARE, (4, 4): GREEN}), GROUND)] == [2]


def test_a_press_that_did_nothing_leaves_the_place_out():
    places = PlacesThatTurn()
    nothing = np.zeros((40, 40), bool)
    row = {(1, 1): BARE, (1, 2): BARE, (1, 3): BARE}
    places.pressed(_at(1, 1), _board(row), _board({**row, (1, 1): RED}), nothing, GROUND)
    places.pressed(_at(1, 3), _board(row), _board(row), nothing, GROUND)
    assert [len(one) for one in places.sets(_board(row), GROUND)] == [2]


def test_a_place_that_stays_as_it_has_come_to_be_has_shown_all_it_can():
    places, nothing = PlacesThatTurn(), np.zeros((40, 40), bool)
    two = {(1, 1): BARE, (1, 2): BARE}
    places.pressed(_at(1, 1), _board(two), _board({**two, (1, 1): RED}), nothing, GROUND)
    assert places.round_from(0) is None
    places.pressed(_at(1, 1), _board({**two, (1, 1): RED}), _board({**two, (1, 1): RED}), nothing, GROUND)
    assert places.round_from(0) == [0, 1] and not places.silent and places.how_often(1, 0) is None


def test_where_one_look_goes_on_to_two_the_look_does_not_say_what_comes():
    """A tile uncovered shows this or that, by what lies about it."""
    each = EachPlace()
    two = {(1, 1): BARE, (1, 2): BARE}
    _press(each, _at(1, 1), _board(two), _board({**two, (1, 1): RED}))
    _press(each, _at(1, 2), _board(two), _board({**two, (1, 2): BLUE}))
    assert each.places.wavers and each.next(_board(two), GROUND) is None


def test_each_is_to_show_what_stands_beside_it():
    each = EachPlace()
    above = {(4, 0): BLUE, (4, 1): RED}
    _turned_round(each, {**above, (5, 1): BARE})
    at, why = each.next(_board({**above, (5, 0): RED, (5, 1): BARE}), GROUND)
    assert at == [each._on(_board({(5, 0): RED}), (32, 2, 36, 6), GROUND)] and "beside" in why
    at, _why = each.next(_board({**above, (5, 0): BLUE, (5, 1): BARE}), GROUND)
    assert 8 <= at[0][1] < 12
    # So set it ended nothing, and is not set again: at most she sees whether the two above turn as well.
    then = each.next(_board({**above, (5, 0): BLUE, (5, 1): RED}), GROUND)
    assert then is None or then[0][0][0] < 32


def test_pairs_say_what_stands_for_what():
    each = EachPlace()
    # Green stands for blue, and pale for red. The pairs stand far from one another, and the two of a pair close together.
    shown = {(0, 0): GREEN, (0, 1): BLUE, (0, 4): 10, (0, 5): RED, (4, 0): 10, (4, 1): GREEN}
    _turned_round(each, {**shown, (5, 1): BARE})
    ways = dict(each._ways(_board({**shown, (5, 0): RED, (5, 1): BARE}), GROUND, list(each.places.sets(_board({**shown, (5, 0): RED, (5, 1): BARE}), GROUND))))
    told = [goal for way, goal in ways.items() if way[0] == "what that stands for: its look"]
    assert {(32, 2, 36, 6): 1, (32, 8, 36, 12): 2} in told


def test_a_look_that_is_asked_for_and_not_known_has_one_turned_round_again():
    each = EachPlace()
    shown = {(0, 0): GREEN, (0, 1): 15, (0, 4): 10, (0, 5): RED, (4, 0): 10, (4, 1): GREEN}
    _turned_round(each, {**shown, (5, 1): BARE})
    each.begin()
    at, why = each.next(_board({**shown, (5, 0): BARE, (5, 1): BARE}), GROUND)
    assert 32 <= at[0][0] < 36 and "more than it did" in why


def test_two_that_are_against_each_other_are_told_by_the_mark_on_both():
    """The second in the row has a dot come up on the first, which nobody pressed."""
    each = EachPlace()
    rest = {(0, 0): BARE, (0, 1): BARE, (1, 0): BARE, (1, 1): BARE}
    one = {**rest, (0, 0): RED}
    two = {**rest, (0, 0): (RED, AGAINST), (0, 1): (RED, AGAINST)}
    other = {**rest, (0, 0): RED, (0, 1): BLUE}
    for at, before, after in ((_at(0, 0), rest, one), (_at(0, 1), one, two), (_at(0, 1), two, other)):
        _press(each, at, _board(before), _board(after))
    assert each.places.against == {AGAINST} and not each.places.otherwise
    assert each.places.stood[0][1] == {(0, 0), (0, 1)} and each.places.stood[1][1] == frozenset()
    fit = list(each._that_fit(each.places.stood, each.places.begins))
    assert (("in one row", True),) in fit and (("in one row", False),) not in fit


def test_a_mark_that_shows_where_nothing_was_set_is_another_matter():
    """A press that changes others in colours they take for themselves turns them, and says nothing against them."""
    each = EachPlace()
    before = {(0, 0): BARE, (0, 1): BARE, (1, 0): RED}
    _press(each, _at(0, 0), _board(before), _board({(0, 0): RED, (0, 1): BARE, (1, 0): RED}))
    _press(each, _at(0, 1), _board(before), _board({(0, 0): RED, (0, 1): RED, (1, 0): BARE}))
    assert not each.places.against and each.places.otherwise == 1


def test_a_board_is_filled_with_none_against_another():
    rows = [(down, across) for down in range(4) for across in range(4)]
    square = (("in one row", True), ("in one column", True))
    found = next(_settings(rows, [1, 2, 3, 4], [(0, 0, 1), (1, 1, 1)], square))
    assert len(found) == 14
    touching = next(_settings([(down, across) for down in range(3) for across in range(3)], [1], [], (("touching", False),)))
    assert len(touching) == 4


def test_the_one_unlike_the_rest_is_pressed_once_as_things_stand():
    each = EachPlace()
    tiles = {(0, 0): RED, (0, 2): RED, (2, 0): RED, (2, 2): (RED, BLUE)}
    at, _why = each.the_one_unlike_the_rest(_board(tiles), GROUND)
    assert 14 <= at[0][0] < 18 and 14 <= at[0][1] < 18
    assert each.the_one_unlike_the_rest(_board(tiles), GROUND) is None
    assert each.the_one_unlike_the_rest(_board({**tiles, (0, 0): BLUE}), GROUND) is None


#: At first sight she ended 10 of these 18 stages, most of them by going through all there was to press.
MOST = {"glossary": 60, "signs": 90, "quarrels": 50, "unrepeated": 65, "unlike": 12, "dots": 50}


@pytest.mark.parametrize("name", sorted(MOST))
def test_a_rule_that_is_shown_is_gone_by(name):
    world = TWENTY_THIRD[name]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while not world.won and world.acts < MOST[name] and (act := her.next()) is not None:
        world.act(act.key, act.at)
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    assert world.won, f"{name}: at stage {world.stage + 1} after {world.acts} acts"


def test_what_is_set_and_ends_nothing_is_handed_in():
    each = EachPlace()
    above, button = {(4, 0): BLUE, (4, 1): RED}, {(2, 5): GREEN}
    _turned_round(each, {**above, **button, (5, 1): BARE})
    lamp = {(0, 5): 10}
    _press(each, _at(2, 5), _board({**above, **button, **lamp}), _board({**above, **button}))
    stands = _board({**above, **button, (5, 0): BLUE, (5, 1): RED})
    at, why = each.next(stands, GROUND)
    assert 14 <= at[0][0] < 18 and "handed in" in why
    # That it ended a stage is kept, and the next time nothing else is tried.
    each.ended()
    each.begin()
    assert each.handed_in_by is not None
    _turned_round(each, {**above, **button, (5, 1): BARE})
    assert each.next(stands, GROUND, ("space",))[0] == at


def test_a_key_may_hand_it_in():
    each = EachPlace()
    above = {(4, 0): BLUE, (4, 1): RED}
    _turned_round(each, {**above, (5, 1): BARE})
    assert each.next(_board({**above, (5, 0): BLUE, (5, 1): RED}), GROUND, ("space",))[0] == ["space"]


# -- a rule read from those that are done -------------------------------------------------------------------------------------------------

LIKE, OTHER = 3, 9


def _with_a_map(picture, row, column, squares):
    """A place that is a map: three squares by three, the middle in a colour of its own."""
    top, left = 1 + 5 * row, 1 + 5 * column
    picture[top:top + 3, left:left + 3] = squares


def _boards(boards, tall=36, wide=36):
    """Boards of three places by three with a map in the middle, by row and column of the first place: the map, and the colours round it."""
    picture = np.full((tall, wide), GROUND, np.int16)
    for (row, column), (squares, colours) in boards.items():
        for down in range(3):
            for across in range(3):
                if (down, across) != (1, 1):
                    top, left = 1 + 5 * (row + down), 1 + 5 * (column + across)
                    picture[top:top + 3, left:left + 3] = colours[down][across]
        _with_a_map(picture, row + 1, column + 1, squares)
    return picture


def _done(squares, middle, other):
    """The colours of a board that is set as its map says."""
    return [[middle if squares[down][across] == LIKE else other for across in range(3)] for down in range(3)]


FIRST = [[LIKE, OTHER, LIKE], [OTHER, RED, LIKE], [OTHER, OTHER, LIKE]]
SECOND = [[OTHER, OTHER, LIKE], [LIKE, BLUE, OTHER], [LIKE, OTHER, OTHER]]
LEFT = [[OTHER, LIKE, OTHER], [LIKE, RED, OTHER], [OTHER, LIKE, LIKE]]


def _set_by_presses(each, boards, last, colours, by_those_done=True):
    """Presses where she is told to until there is nothing more to set, each turning a place of the last board between two colours."""
    presses = []
    for _press_of_hers in range(20):
        picture = _boards({**boards, last: (LEFT, colours)})
        if (found := each.next(picture, GROUND, by_those_done=by_those_done)) is None:
            return presses
        (at,), why = found
        if why == "all is set, and is to be handed in":
            return presses
        row, column = (at[0] - 1) // 5 - last[0], (at[1] - 1) // 5 - last[1]
        presses.append((row, column))
        colours[row][column] = BLUE if colours[row][column] == RED else RED
        each.pressed(at, picture, _boards({**boards, last: (LEFT, colours)}), np.zeros(picture.shape, bool), GROUND)
    return presses


def _touched(each, boards, last, colours):
    """One place of the last board turned, and turned back."""
    for _twice in range(2):
        before = _boards({**boards, last: (LEFT, colours)})
        colours[0][0] = BLUE if colours[0][0] == RED else RED
        each.pressed((1 + 5 * last[0] + 1, 1 + 5 * last[1] + 1), before, _boards({**boards, last: (LEFT, colours)}), np.zeros(before.shape, bool), GROUND)


def test_a_rule_is_read_from_boards_that_are_done_and_the_last_is_set_by_it():
    each, colours = EachPlace(), [[RED] * 3 for _row in range(3)]
    boards = {(0, 0): (FIRST, _done(FIRST, RED, BLUE)), (0, 4): (SECOND, _done(SECOND, BLUE, RED))}
    _touched(each, boards, (4, 0), colours)
    presses = _set_by_presses(each, boards, (4, 0), colours)
    wanted = _done(LEFT, RED, BLUE)
    assert all(colours[row][column] == wanted[row][column] for row in range(3) for column in range(3) if (row, column) != (1, 1))
    assert len(presses) == len(set(presses)) == sum(one == BLUE for row in wanted for one in row) - (wanted[1][1] == BLUE)
    assert each.solved.rules[0][0].startswith("a square is the look of the middle")


def test_a_rule_read_once_holds_where_nothing_is_shown_done():
    each, colours = EachPlace(), [[RED] * 3 for _row in range(3)]
    boards = {(0, 0): (FIRST, _done(FIRST, RED, BLUE)), (0, 4): (SECOND, _done(SECOND, BLUE, RED))}
    _touched(each, boards, (4, 0), colours)
    _set_by_presses(each, boards, (4, 0), colours)
    each.ended()
    each.begin()
    again = [[BLUE] * 3 for _row in range(3)]
    _touched(each, {}, (1, 1), again)
    _set_by_presses(each, {}, (1, 1), again)
    wanted = _done(LEFT, RED, BLUE)
    assert all(again[row][column] == wanted[row][column] for row in range(3) for column in range(3) if (row, column) != (1, 1))


def test_boards_that_agree_in_nothing_show_no_rule():
    each, colours = EachPlace(), [[RED] * 3 for _row in range(3)]
    askew = [[RED, RED, BLUE], [RED, RED, RED], [BLUE, RED, BLUE]]
    boards = {(0, 0): (FIRST, askew), (0, 4): (SECOND, _done(SECOND, BLUE, RED))}
    _touched(each, boards, (4, 0), colours)
    assert each.next(_boards({**boards, (4, 0): (LEFT, colours)}), GROUND, by_those_done=True) is None and not each.solved.rules
