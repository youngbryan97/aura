"""A game of hers still under way in a window, and who carries it on: a run somebody asked for, or her practice.

A game on the board is hers until it ends. A run somebody asked for carries on whichever game of hers is under way in
the window; her practice carries on only its own, and leaves the application to a game somebody asked for.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.BoardOfPieces")


def taken_up(retained: Any, owner: Any, practising: bool, target_app: str) -> bool:
    """Whether a game of hers kept for this window is carried on by a run not asked to resume it: one still under way,
    in the same window. A run somebody asked for carries on either kind, and a game her practice began is somebody's
    game from then on. Her practice carries on only its own, and leaves a game somebody asked for to them.

    LIVE 14 December 2026, asked for a new game against Stockfish at full strength, she found a game her practice had
    begun in the same window against it at full strength, five moves in, could not find how to start another beside it,
    and asked for a person."""
    if retained is None or retained.owner != owner:
        return False
    if not (getattr(retained.session, "in_progress", False) or getattr(retained.session, "pending", None) is not None):
        return False
    begun_in_practice = bool(getattr(retained, "kept_for", {}).get("practice"))
    if practising and not begun_in_practice:
        return False
    if begun_in_practice and not practising:
        retained.kept_for = {**retained.kept_for, "practice": False}
        logger.info("the game her practice began in %s is carried on as a game somebody asked for", target_app)
    logger.info("a game of hers is under way in %s, %d moves in: she carries it on", target_app,
                getattr(retained.session.game, "made", 0))
    return True


def a_game_asked_for_holds(target_app: str) -> bool:
    """Whether a game of hers that somebody asked for is still under way in ``target_app``, held this sitting or kept
    for the window it is in: her practice leaves the application to it, for a game of practice begun there takes its
    board. LIVE 14 December 2026 a game against Stockfish at full strength was given up 28 moves in; 35 minutes later,
    nobody at the machine, her practice began a game of its own in the same window, and the board of the game asked for
    was gone."""
    from core.capabilities import window_server
    from core.runtime.process_identity import capture_identity

    from . import retained_board_session as checkpoints
    from . import screen_pursuit_board_of_pieces as board

    def asked_and_going(held: Any) -> bool:
        return (held is not None and not bool(getattr(held, "kept_for", {}).get("practice"))
                and (bool(getattr(held.session, "in_progress", False))
                     or getattr(held.session, "pending", None) is not None))

    if any(asked_and_going(held) and getattr(held, "kept_for", {}).get("target_app") == target_app
           for held in board._SUSPENDED_GAMES.values()):
        return True
    try:
        window = window_server.window_of(target_app)
        identity = capture_identity(window) if window is not None else None
        if identity is None:
            return False
        held = checkpoints.load(window.owner.casefold(), (window.pid, window.number), identity.create_time)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("whether a game asked for is under way in %s could not be read (%s)", target_app, exc)
        return False
    return asked_and_going(held)
