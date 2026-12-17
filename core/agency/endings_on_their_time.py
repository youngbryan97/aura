"""The endings a game in play can still come down to, worked out to the end while the other side thinks.

Her practice works small endings out between games, smallest first (core/agency/practising_between_games.py). A
game in play names the endings that matter to it: every smaller set of the pieces on its board that keeps the pieces
the game keeps safe. While the other side thinks, she works out one of them under the rules she holds now, the
smallest first and, among endings of one size, the strongest pieces first. Her turn stops it. An ending finished
meanwhile is in her search from her next turn on, and in her record of the board after the game.

LIVE 17 December 2026 her record held fourteen endings of three pieces, and none stood for her rules: the name an
ending is kept under had changed with the code, not her rules. Her practice had not run for eleven hours, so every
proof the solver can make reached none of her games. Three-piece endings under her rules took 0.2 to 1.8 s each.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("Aura.EndingsOnTheirTime")


class EndingsOnTheirTime:
    """One ending at a time, worked out in a thread of its own on the other side's time, under a control her turn
    cancels. ``kept`` is the endings the game began with. They are copied, and the copy is changed only on her event
    loop: her search reads the endings it is given in threads of its own."""

    def __init__(self, kept: dict[tuple, Any]) -> None:
        self.kept = dict(kept)
        self.finished: dict[tuple, Any] = {}
        self._stopped: Counter[tuple] = Counter()
        self._thread: threading.Thread | None = None
        self._control: Any = None
        self._working: tuple | None = None
        self._held: dict[tuple, Any] = {}
        self._began = 0.0
        self._family: Any = None
        # The position last found with nothing to work out, or whose ending was begun: not looked at again until the
        # board or the endings held change.
        self._looked_at: Any = None

    def start(self, family_of: Callable[[], Any], position: Any, seconds: float) -> None:
        """Begin the next ending this position can come down to, where none is being worked out and one is left.
        ``family_of`` gives the rules she holds now; it is asked only where something may be begun."""
        from core.agency.searching_by_kind import _compiled
        from core.agency.what_a_small_ending_comes_to import an_ending_worked_out

        if self._thread is not None or seconds <= 0 or position.key() == self._looked_at:
            return
        self._looked_at = position.key()
        engine = _compiled()
        if engine is None or not hasattr(engine, "EndingControl"):
            # Without a control her turn could not stop it, and her turn's cores are her search's.
            return
        family = family_of()
        pieces = self.next_for(family, position)
        if pieces is None:
            return
        room = _room_for_an_ending(self.kept)
        if room <= 0:
            return
        control = engine.EndingControl()
        held = dict(self.kept)
        squares = family.rows * family.columns
        # A dense table names each placement by its squares alone, and stands while the rules of its own kinds hold.
        # Past the room it would take, the indexed form is used, which stands only while every rule she holds does.
        dense = 2 * 2 * squares ** len(pieces)
        indexed = dense > room

        def work() -> None:
            try:
                an_ending_worked_out(family, pieces, seconds=seconds, held=held, workers=1, compact=indexed,
                                     distinct=indexed, working_bytes=room, control=control)
            except (MemoryError, OSError, RuntimeError, ValueError) as why:
                logger.info("the ending %s was not worked out on the other side's time (%s)", pieces, why)

        self._control, self._working, self._held, self._began = control, pieces, held, time.monotonic()
        self._family = family
        self._thread = threading.Thread(target=work, name="ending-on-their-time", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Her turn: the ending being worked out stops, and what it had not finished is not used."""
        if self._control is not None and self._thread is not None and self._thread.is_alive():
            self._control.cancel()

    def into(self, endings: dict[tuple, Any] | None) -> dict[tuple, Any] | None:
        """``endings`` with every ending finished since, under the rules it was begun under; those also go into the
        game's record of endings. The same dictionary where nothing was finished."""
        from core.agency.what_a_small_ending_comes_to import _stands

        thread, family = self._thread, self._family
        if thread is None or thread.is_alive():
            return endings
        self._thread, self._looked_at = None, None
        working, held = self._working, self._held
        self._working, self._held, self._control = None, {}, None
        # The endings it leads into are worked out first, so one stopped by her turn may leave some of them finished.
        new = {pieces: ending for pieces, ending in held.items()
               if _stands(ending, family) is not None and _stands(self.kept.get(pieces), family) is None}
        self.kept.update(new)
        self.finished.update(new)
        if working in new:
            logger.info("worked out the ending %s on the other side's time in %.1f s, and %d it leads into",
                        working, time.monotonic() - self._began, len(new) - 1)
        elif working is not None:
            self._stopped[working] += 1
        return {**(endings or {}), **new} if new else endings

    def close(self) -> dict[tuple, Any]:
        """The game is over: the ending being worked out stops, without waiting on it, and the endings finished
        this game are given back."""
        self.stop()
        self.into(None)
        return dict(self.finished)

    def next_for(self, family: Any, position: Any) -> tuple | None:
        """The ending worth working out next: the smallest the pieces on the board can come down to, keeping the
        pieces the game keeps safe, and among those of one size the one whose pieces reach furthest; one stopped by
        her turn more often goes after the rest. None where every one within reach stands already."""
        from core.agency.searching_by_kind import _reached_on_empty
        from core.agency.what_a_small_ending_comes_to import (
            ENDING_PRACTICE_MAX_PIECES,
            _material_subsets,
            _stands,
            has_speculative_movements,
        )

        on_board = Counter(piece for piece in position.cells.values() if piece[1] in family.kinds)
        required = Counter({piece: count for piece, count in on_board.items() if family.kind(piece[1]).royal})
        if not required and family.no_move_unattacked == "draw" and not any(
                kind.wins_arriving for kind in family.kinds.values()):
            return None
        standing = [pieces for pieces, ending in self.kept.items() if _stands(ending, family) is not None]
        least = max(3, 1 + required.total())
        through = min(ENDING_PRACTICE_MAX_PIECES, on_board.total(),
                      1 + max(map(len, standing), default=least - 1))
        extras = on_board - required
        merit = {kind: _reached_on_empty(family, kind) for _, kind in extras}
        fixed = tuple(required.elements())
        candidates = []
        for size in range(max(2, len(fixed) + 1), through + 1):
            for chosen in _material_subsets(extras, size - len(fixed)):
                pieces = tuple(sorted((*fixed, *chosen)))
                if pieces in standing or has_speculative_movements(family, pieces):
                    continue
                candidates.append((self._stopped[pieces], size, -sum(merit[kind] for _, kind in chosen), pieces))
        return min(candidates)[3] if candidates else None


def _room_for_an_ending(kept: dict[tuple, Any]) -> int:
    """The share of the machine's free memory her practice gives an ending, less the endings already held."""
    from core.agency.practising_between_games import _ending_practice_room

    held = sum(ending.values.nbytes for ending in kept.values()
               if getattr(ending, "complete", False) and getattr(ending, "paged_values", None) is None)
    return _ending_practice_room() - held
