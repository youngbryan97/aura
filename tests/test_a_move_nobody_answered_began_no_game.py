"""A move of hers that nobody answered was made on a board no game was begun on
(core/skills/screen_pursuit_board_of_pieces.py).

LIVE 7 December 2026, at her practice in En Croissant, she followed a getting-started page's steps for installing it,
pressed "Open" on the analysis board for its "Open the .dmg", and played d4 there. Nobody answered, and she said she did
not think the game had started. The steps she had followed were kept all the same as how a game against the other player
is begun, because one move of hers counted as the game begun.
"""
from __future__ import annotations

import time

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.skills import screen_pursuit_board_of_pieces as boards
from tests.test_a_practice_game_her_time_ran_out_on_is_put_away import _a_board


@pytest.mark.asyncio
@pytest.mark.parametrize(("came", "began"), [
    ({"ended": "not answered", "moves": 1, "theirs": 0}, False),
    ({"ended": "not taking moves", "moves": 0, "theirs": 0}, False),
    ({"ended": "out of time", "moves": 3, "theirs": 2}, True),
    ({"ended": "checkmate", "moves": 1, "theirs": 1}, True),
])
async def test_what_was_asked_began_only_where_a_game_did(monkeypatch, came, began) -> None:
    window = _a_board(monkeypatch, [])
    told: list[dict] = []

    async def played(*_args, **_kwargs):
        return dict(came)

    monkeypatch.setattr(playing, "play_pieces_by_kind", played)
    monkeypatch.setattr("core.skills.screen_pursuit_a_setting.what_was_asked_began", told.append)
    await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {})
    assert bool(told) is began
