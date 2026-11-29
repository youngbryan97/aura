"""A numbered list her record holds is told as the record holds it (core/conversation/a_list_told_as_its_record_holds_it.py).

LIVE 29 November 2026 her record of a game held "1. d2-d4 d7-d5 2. c2-c4 d5xc4 ...", and her account of it began
"1. e5" and had her promote twice in a game with no promotion in it. Bryan asked the same morning whether the move list
was prompt engineered: the moves are her search's, and the list in her account was her model's retelling of them.
"""
from __future__ import annotations

import asyncio

import pytest

from core.conversation.a_list_told_as_its_record_holds_it import held_to_the_lists_it_holds, numbered_runs

pytestmark = pytest.mark.unit

RECORD = ("I won. 26 of my moves and 25 of theirs. The moves, mine first in each pair: 1. d2-d4 d7-d5 2. c2-c4 d5xc4 "
          "3. e2-e3 b7-b5.")


def test_a_record_s_numbered_list_is_read_item_by_item() -> None:
    assert numbered_runs(RECORD) == [[(1, "d2-d4 d7-d5"), (2, "c2-c4 d5xc4"), (3, "e2-e3 b7-b5")]]
    assert numbered_runs("Nothing numbered here.") == []


def test_a_list_told_otherwise_is_put_back_as_the_record_has_it_and_the_rest_stands() -> None:
    told = "Done, here's how it went:\n\n1. e5\n2. Qxa8 ... Qb6\n3. dxc8=Q+ (promoted) ... Rxc8\n\nThe app is closed now."
    held = held_to_the_lists_it_holds(told, RECORD)
    assert "1. d2-d4 d7-d5\n2. c2-c4 d5xc4\n3. e2-e3 b7-b5" in held
    assert "promoted" not in held and "Qxa8" not in held
    assert held.startswith("Done, here's how it went:") and held.endswith("The app is closed now.")


def test_a_list_told_as_it_is_and_an_account_with_no_list_are_left_as_they_are() -> None:
    same = "How it went:\n1. d2-d4 d7-d5\n2. c2-c4 d5xc4"
    assert held_to_the_lists_it_holds(same, RECORD) == same
    words = "I won in 26 moves, and closed the app."
    assert held_to_the_lists_it_holds(words, RECORD) == words
    assert held_to_the_lists_it_holds("1. x\n2. y", "A record with no list.") == "1. x\n2. y"


def test_her_account_of_a_game_is_held_to_the_record_s_moves(monkeypatch) -> None:
    import core.skills.watching_along as watching_along
    import interface.routes.chat_desktop_objective as desktop

    async def her_turn(request, seen, history, *, room_to_say=None):
        return "Here's the game:\n1. e5\n2. Qxa8 ... Qb6\nI won."

    monkeypatch.setattr(watching_along, "her_turn", her_turn)
    monkeypatch.setattr(desktop, "_her_tool_names", lambda: [])
    told = asyncio.run(desktop._her_account_of_a_game("play a game", RECORD))
    assert "1. d2-d4 d7-d5" in told and "Qxa8" not in told and told.endswith("I won.")
