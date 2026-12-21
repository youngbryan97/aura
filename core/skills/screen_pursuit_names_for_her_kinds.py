"""Names for the kinds of piece on a board she meets in a window, as her game there begins.

Four things can name a kind, asked in this order: the name the window itself gives each image on the board, the symbol
a font draws that her kinds' drawings are read as, what is written of how the pieces of that name go, held against how
she has seen her kinds go, and what her eyes call a piece they are shown. What the names are
for, and which of them she keeps, is her rules' to say (core/agency/how_the_pieces_move.py).

Nothing here knows a game or an application.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.BoardOfPieces")

__all__ = ["named_by_their_drawings", "named_by_what_is_written", "names_for_her_kinds", "object_names_from_appearance",
           "object_names_on_the_board"]

#: A piece is shown to her eyes in the whole window and again in a crop this many squares across round it, and a name
#: is kept where both agree (HowThePiecesMove.names_observed_at). Measured 7 December 2026 on En Croissant's start, 18
#: pieces: the whole window read 11 right, a crop three squares across 13, a crop two across 12.
NAMING_CROP_SQUARES = 3.0
#: How much of what is written of a piece is read: its opening, which says what it is and how it goes, and no more than
#: her entailment reader takes in at once.
WRITTEN_CHARS = 1200


def object_names_on_the_board(window: Any, seat: Any, picture: Any) -> dict:
    """Read named images at occupied squares in the captured window's coordinate space."""
    from ApplicationServices import AXUIElementCopyElementAtPosition, AXUIElementCreateApplication

    from core.capabilities import window_server

    from .their_player import _read

    root = AXUIElementCreateApplication(window.pid)
    left, top, width, height = window.bounds
    found = {}
    for square in seat.start:
        x, y = seat.centre_share(square, picture)
        if not (0 <= x < 1 and 0 <= y < 1):
            continue
        error, image = AXUIElementCopyElementAtPosition(root, left + x * width, top + y * height, None)
        if error or image is None or _read(image, "AXRole") != "AXImage":
            continue
        name = _read(image, "AXTitle") or _read(image, "AXDescription")
        if isinstance(name, str):
            found[square] = name
    current = window_server.window_of(window.owner, on_screen_only=True)
    return found if current is not None and (current.pid, current.number, current.bounds) == (
        window.pid, window.number, window.bounds) else {}


def named_by_their_drawings(seat: Any, picture: Any) -> Any:
    """Her kinds read as one set of the symbols fonts draw, each kind by every piece of it on the board as it began
    (core/perception/kinds_named_by_drawn_symbols.py): the Naming, or None where no set has as many members."""
    from core.perception.kinds_named_by_drawn_symbols import named_apart
    from core.perception.pieces_by_their_look import drawn_on

    inks: dict[str, list] = {}
    for square, (_side, kind) in seat.start.items():
        row, column = seat.seen_square(square)
        inks.setdefault(kind, []).append(drawn_on(seat.lattice.square(picture, row, column)))
    return named_apart(inks)


def named_by_what_is_written(learned: Any, naming: Any) -> dict[str, str]:
    """{kind: name} for her kinds read as a set of symbols, by how each goes as she has seen it and what her library's
    article on each name says of it (core/agency/kinds_named_by_how_they_go.py): the article titled by the name and,
    in its brackets, by the set's own words. {} where she has yet to learn how they go. Not on the event loop."""
    from core.agency.kinds_named_by_how_they_go import named_by_how_they_go
    from core.epistemics.what_her_record_refutes import how_far_each_follows
    from core.knowledge.local_corpus import get_local_corpus_store

    if learned is None:
        return {}
    goes = learned.family().kinds
    names = {word for words in naming.given.values() for word in words} | set(naming.names.values())
    of_the_set = {word.casefold() for word in naming.set_of}
    written: dict[str, str] = {}
    for name, articles in get_local_corpus_store().titled_many(sorted(names), passage_chars=WRITTEN_CHARS).items():
        for article in articles:
            title, _, sense = article.title.casefold().partition(" (")
            if title == name.casefold() and of_the_set & set(sense.rstrip(")").split()) and article.snippet:
                written.setdefault(name, article.snippet)
    return named_by_how_they_go({kind: goes[kind].steps if kind in goes else () for kind in naming.given},
                                {kind: set(words) for kind, words in naming.given.items()}, written,
                                how_far_each_follows)


async def names_for_her_kinds(target_app: str, seat: Any, picture: Any, known: set[str], learned: Any) -> None:
    """Names for her kinds as the game begins, put on the seat for her play to take in. Her kinds' drawings are read
    first, unless every kind is named already by more than her eyes; then what is written of the pieces they are drawn
    as; her eyes then read only the kinds still unnamed.

    Her eyes' readings are not held against the words each font gave a kind its drawings left unnamed. On her En
    Croissant window on 8 December 2026 the fonts gave her queen "king" and her king "queen", as her eyes do: her eyes
    read both "king", and that clash kept both unnamed. Throwing out the king's reading as one no font gave would have
    named her queen "king"."""
    by = getattr(learned, "named_by", {})
    if any(by.get(kind) not in ("shown", "drawn like", "goes as written") for _side, kind in seat.start.values()):
        try:
            naming = await asyncio.to_thread(named_by_their_drawings, seat, picture)
        except (ImportError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.info("her kinds' drawings in %r were not read as a set of symbols: %r", target_app, exc)
            naming = None
        if naming is not None:
            logger.info("her kinds in %r read as the symbols %s, fit %.3f against %.3f: %s", target_app,
                        " ".join(naming.set_of), naming.fit, naming.bar, naming.names if naming.cleared else "none")
        if naming is not None and naming.cleared:
            seat.drawn_opening_labels = {square: naming.names[kind] for square, (_side, kind) in seat.start.items()
                                         if kind in naming.names}
            known = known | set(naming.names)
            try:
                written = await asyncio.to_thread(named_by_what_is_written, learned, naming)
            except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.info("what is written of her kinds in %r was not read: %r", target_app, exc)
                written = {}
            logger.info("her kinds in %r go as is written of: %s", target_app, written or "none")
            seat.written_opening_labels = {square: written[kind] for square, (_side, kind) in seat.start.items()
                                           if kind in written and kind not in naming.names}
            known = known | set(written)
    seat.visual_opening_labels = await object_names_from_appearance(seat, picture, known)


async def object_names_from_appearance(seat: Any, picture: Any, known: set[str]) -> dict:
    """Her eyes' readings of two pieces of each kind not in ``known``, or of the one there is, each piece shown in the
    whole window and in a crop NAMING_CROP_SQUARES across round it: {square: (whole, crop)}, "" for a way her eyes did
    not read. A name is hers to keep only where every kind was read (HowThePiecesMove.names_observed_at), and nothing
    waits for them, so each look has a look's own limit: given the middle length of her last looks for each, as they
    were until 21 December 2026, half the time they ended with the last kind unread."""
    from core.perception.what_things_look_like import LOOK_TIMEOUT_S, sighting_at

    samples: dict[str, list[tuple[int, int]]] = {}
    for square, (_, kind) in seat.start.items():
        if kind not in known:
            samples.setdefault(kind, []).append(square)
    asked = [square for squares in samples.values() for square in dict.fromkeys((squares[0], squares[-1]))]
    named: dict[tuple[int, int], tuple[str, ...]] = {}
    lattice = seat.lattice
    height, width = picture.shape[:2]
    ways = 2
    try:
        async with asyncio.timeout(ways * len(asked) * LOOK_TIMEOUT_S):
            for square in asked:
                row, column = seat.seen_square(square)
                x, y = lattice.centre(row, column)
                half_w, half_h = 0.43 * lattice.width, 0.43 * lattice.height
                box = (x - half_w, y - half_h, x + half_w, y + half_h)
                if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                    continue
                reach_w, reach_h = NAMING_CROP_SQUARES * lattice.width / 2, NAMING_CROP_SQUARES * lattice.height / 2
                left, top = max(0, int(x - reach_w)), max(0, int(y - reach_h))
                right, bottom = min(width, int(x + reach_w) + 1), min(height, int(y + reach_h) + 1)
                crop = picture[top:bottom, left:right].copy()
                readings = []
                for frame, at in ((picture, box), (crop, (box[0] - left, box[1] - top, box[2] - left, box[3] - top))):
                    sighting = await sighting_at(frame, at)
                    readings.append(sighting.what if sighting is not None else "")
                if any(readings):
                    named[square] = tuple(readings)
    except (AttributeError, ImportError, OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
        logger.debug("visual object naming ended: %s", type(exc).__name__)
    return named
