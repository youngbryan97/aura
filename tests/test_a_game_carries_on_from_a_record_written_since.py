"""A game of hers carries on from her record where somebody wrote it since a game of hers last kept it.

LIVE 13 December 2026 a practice game put away at 15:01 was gone on with at 17:21 from the rehearsal it began with at
14:48. When it ended it wrote that rehearsal back, over four rounds of lessons her practice had kept between.
"""

from __future__ import annotations

from types import SimpleNamespace

from core.agency.playing_pieces_by_kind import BoardSession
from core.cognition.the_furthest_she_has_got import WhatFailedWhere
from core.runtime import what_she_learned
from core.skills import screen_pursuit_board_of_pieces as pursuit


def test_a_record_written_by_somebody_else_reads_as_another_writing() -> None:
    world = "a board written twice"
    what_she_learned.remember(world, {"rounds": 1})
    kept_by_her_game = what_she_learned.which_writing(world)

    assert kept_by_her_game is not None
    assert what_she_learned.which_writing(world) == kept_by_her_game

    what_she_learned.remember(world, {"rounds": 2})

    assert what_she_learned.which_writing(world) != kept_by_her_game


def test_nothing_kept_is_no_writing() -> None:
    assert what_she_learned.which_writing("a board never kept") is None


def test_a_game_given_her_record_keeps_what_it_rehearsed_and_lets_its_copy_go() -> None:
    in_hand = SimpleNamespace(samples_x=[[1.0, 2.0]], samples_y=[0.5], rounds=9)
    recorded = SimpleNamespace(samples_x=[], samples_y=[], rounds=3)
    found_since = WhatFailedWhere(ruled_out={"a place": {"an act"}})
    keep = {"pieces_rehearsal": in_hand, "pieces_went_wrong": WhatFailedWhere()}
    kept = {"rehearsal": recorded, "went_wrong": found_since}

    pursuit._carry_on_from_her_record(keep, kept, None)

    assert "pieces_rehearsal" not in keep and "pieces_went_wrong" not in keep
    assert recorded.samples_y == [0.5] and recorded.samples_x == [[1.0, 2.0]]


def test_a_game_gone_on_with_takes_her_record_and_not_the_copy_it_was_put_away_with() -> None:
    put_away_with = SimpleNamespace(samples_x=[[3.0]], samples_y=[0.25], rounds=40)
    recorded = SimpleNamespace(samples_x=[], samples_y=[], rounds=12)
    found_since = WhatFailedWhere(suspected={"a place": {"an act": 120}})
    session = BoardSession(game=SimpleNamespace(went_wrong=WhatFailedWhere()), rehearsal=put_away_with)
    retained = SimpleNamespace(session=session)

    pursuit._carry_on_from_her_record({}, {"rehearsal": recorded, "went_wrong": found_since}, retained)

    assert session.rehearsal is None
    assert session.game.went_wrong is found_since
    assert recorded.samples_y == [0.25]


def test_with_no_rehearsal_in_her_record_what_she_has_in_hand_stays() -> None:
    in_hand = SimpleNamespace(samples_x=[], samples_y=[], rounds=2)
    session = BoardSession(game=None, rehearsal=in_hand)
    keep = {"pieces_rehearsal": in_hand}

    pursuit._carry_on_from_her_record(keep, {"rehearsal": None, "went_wrong": None}, SimpleNamespace(session=session))

    assert keep["pieces_rehearsal"] is in_hand and session.rehearsal is in_hand


def test_a_game_sees_her_practice_wrote_since_it_kept_her_record() -> None:
    record = "a board practised between games"
    what_she_learned.remember(record, {"worth": {"rounds": 236}})
    pursuit._KEPT_BY_HER_GAMES[record] = what_she_learned.which_writing(record)
    try:
        assert what_she_learned.which_writing(record) == pursuit._KEPT_BY_HER_GAMES[record]

        what_she_learned.remember(record, {"worth": {"rounds": 240}})

        assert what_she_learned.which_writing(record) != pursuit._KEPT_BY_HER_GAMES[record]
    finally:
        pursuit._KEPT_BY_HER_GAMES.pop(record, None)
