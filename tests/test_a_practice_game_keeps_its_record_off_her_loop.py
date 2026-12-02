"""A practice game reads and keeps her record in a thread, not on her event loop.

A practice game is a coroutine on her event loop. Once the game ended it read her record of the board, and kept it
again with the game's points, there on the loop: LIVE 1 December 2026 the keep fsynced on the loop (lockdep said so,
"reached from the coroutine practising_between_games.py in _a_practice_game"), and every task of hers waited on the
disk. Now the reads and the keep are made in a thread.
"""
from __future__ import annotations

import asyncio
import threading

from tests.test_she_plays_where_her_results_vary_and_her_keeps_answer_there import _a_rehearsal


def test_the_record_a_practice_game_keeps_is_read_and_written_off_the_loop(monkeypatch) -> None:
    import core.agency.practising_between_games as practice
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.container import ServiceContainer

    class _Engine:
        async def execute(self, skill, params, context=None):
            return {"handed_over": {"ended": "won", "settings_set": {"the other player's strength": "4"}}}

    on: dict[str, bool] = {}

    def where(what):
        def called(*_args, **_kwargs):
            on[what] = threading.current_thread() is threading.main_thread()
            return {"keep": None, "read": (1, 1), "held": {"app": "A Board App"},
                    "last": ("a-board", (1, 2))}[what]
        return called

    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        lambda name, default=None: _Engine() if name == "capability_engine" else real_get(name, default))
    monkeypatch.setattr(board, "_keep_what_she_learned", where("keep"))
    monkeypatch.setattr(practice, "_written_now", where("read"))
    monkeypatch.setattr(practice, "_held", where("held"))
    monkeypatch.setattr(practice, "_the_board_she_last_played", where("last"))
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App", "looks": None, "rules": None},
                                            "rehearsal": _a_rehearsal()})
    came = asyncio.run(practice._a_practice_game("a-board", "A Board App", 4))
    assert came is not None and came["points"] == 1.0
    assert on == {"read": False, "held": False, "keep": False, "last": False}
