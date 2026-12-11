"""A game she made, as she plays one; and a game she has played, as she makes one.

What she makes a game of pieces on squares from is a course for her board engine (core/making/pieces/game.js): sides, kinds
that step, slide, leap or hop, what they become, where they begin and how it ends. What she plays one by is a family of rules
(core/agency/pieces_by_their_kind.py): kinds that leap, ride or step, take over, take again, become another on the far row, or
are royal. The two were written apart, and a game she made could not be played by her own player, nor a game she had learned
by playing be made. Here each is read as the other, square for square and way for way, and what one says that the other has
no way to say is named, and left out of neither silently.

Squares: the board engine counts rows from the top of the view, the player's back row at the bottom; her player counts them
from the first side's back row. A way of moving: the engine's [column, row] with forward up for the first side; her player's
(forward, rightward) as each side faces.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from core.agency.pieces_by_their_kind import FIRST, SECOND, Family, Kind, Position, Step, all_ways

__all__ = ["DIRS", "course_of", "ends_held_apart", "ends_written_as_terms", "family_of", "position_of", "reading"]

#: The engine's named ways (game.DIRS), as (forward, rightward) for the side that moves.
DIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "orthogonal": ((1, 0), (-1, 0), (0, -1), (0, 1)),
    "diagonal": ((1, -1), (1, 1), (-1, -1), (-1, 1)),
    "forward": ((1, 0),),
    "backward": ((-1, 0),),
    "sideways": ((0, -1), (0, 1)),
    "forward diagonal": ((1, -1), (1, 1)),
    "backward diagonal": ((-1, -1), (-1, 1)),
}
DIRS["all"] = DIRS["orthogonal"] + DIRS["diagonal"]

#: What a way of the engine's may land on, as her player says it.
_MAY = {"empty": "moves", "rival": "takes", "either": "either"}


def _ways(dirs: Any) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for name in ([dirs] if isinstance(dirs, str) else list(dirs or ["all"])):
        for way in DIRS.get(str(name).lower(), ()):
            if way not in out:
                out.append(way)
    return tuple(out)


def _start(course: dict[str, Any]) -> dict[tuple[int, int], tuple[int, str]]:
    """Where each piece begins, in her player's squares, placed as the engine places them (game.begin): rows counted from
    each side's own back row, and a square already taken left as it was."""
    rows, columns = int(course["rows"]), int(course["columns"])
    two = course.get("sides", 2) != 1
    cells: dict[tuple[int, int], tuple[int, str]] = {}
    names = {str(k["name"]).lower(): str(k["name"]) for k in course.get("kinds") or []}
    for p in course.get("start") or []:
        kind = names.get(str(p.get("kind", "")).lower())
        if kind is None:
            continue
        sides = ([FIRST, SECOND] if two else [FIRST]) if p.get("side") == "both" else [int(p.get("side") or 0)]
        for side in sides:
            def put(c: int, own_row: int, side: int = side, kind: str = kind) -> None:
                row = own_row if side == FIRST else rows - 1 - own_row
                if 0 <= c < columns and 0 <= row < rows and (row, c) not in cells:
                    cells[(row, c)] = (side, kind)
            for c, r in p.get("at") or []:
                put(int(c), int(r))
            for i in range(int(p.get("rows") or 0)):
                for c in range(columns):
                    top_row = rows - 1 - i if side == FIRST else i
                    dark = (c + top_row) % 2 == 1
                    if not p.get("squares") or p.get("squares") == "all" or (p.get("squares") == "dark") == dark:
                        put(c, i)
    return cells


def family_of(course: dict[str, Any], *, apart: bool = False) -> tuple[Family | None, list[str]]:
    """The game a course makes, as her player holds a game; and what of the course her player has no way to hold. None
    where what is left out would make it another game. With ``apart``, an end written as a floor term is not counted as
    left out, nor one told of a board as it stands: the caller holds its games to them apart from the family, as the board
    engine does (``ends_held_apart``)."""
    gaps: list[str] = []
    if course.get("sides", 2) == 1:
        gaps.append("it is played alone, and her player plays against another")
    if course.get("adds"):
        gaps.append("pieces are put down on the board, and her player only moves pieces that stand on it")
    reach_wins = [e for e in course.get("ends") or [] if e.get("when") == "reach" and e.get("then", "wins") == "wins"
                  and e.get("n") in (None, 1) and e.get("at") in (None, "far row")]
    stuck = next((e for e in course.get("ends") or [] if e.get("when") == "no moves"), None)
    kinds: dict[str, Kind] = {}
    royal_game = any(k.get("royal") for k in course.get("kinds") or [])
    for k in course.get("kinds") or []:
        name = str(k["name"])
        steps: list[Step] = []
        again: set[bool] = set()
        ones = [m for m in k.get("moves") or [] if m.get("how") == "step" and int(m.get("n") or 1) == 1]

        def covered(m: dict[str, Any], ones: list[dict[str, Any]] = ones) -> bool:
            """Whether a step of exactly two squares is her player's step of up to two: its first square, each way and onto
            what it lands on, is a move of a one-square step already (core/agency/pieces_by_their_kind.py ``rides``)."""
            to = m.get("to") or "either"
            return any(set(_ways(m.get("dirs"))) <= set(_ways(one.get("dirs"))) and (one.get("to") or "either") in {to, "either"}
                       and (not one.get("first") or bool(one.get("first")) == bool(m.get("first"))) for one in ones)
        for m in k.get("moves") or []:
            how, to = m.get("how"), m.get("to")
            if how == "leap":
                a, b = (list(m.get("by") or [1, 2]) + [0, 0])[:2]
                steps.append(Step(all_ways((int(a), int(b))), rides=1, may=_MAY.get(to or "either", "either"),
                                  only_unmoved=bool(m.get("first"))))
            elif how == "slide":
                steps.append(Step(_ways(m.get("dirs")), rides=0, may=_MAY.get(to or "either", "either"),
                                  only_unmoved=bool(m.get("first"))))
            elif how == "step":
                n = int(m.get("n") or 1)
                if n > 2 or (n == 2 and not covered(m)):
                    gaps.append(f"a {name} steps exactly {n} squares, and her player's longer step goes one square or more")
                    continue
                steps.append(Step(_ways(m.get("dirs")), rides=n, may=_MAY.get(to or "either", "either"), only_unmoved=bool(m.get("first"))))
            elif how == "hop":
                if m.get("over") == "any" or m.get("takes") is False:
                    gaps.append(f"a {name} jumps over {'any piece' if m.get('over') == 'any' else 'a piece'}"
                                f"{' and takes nothing' if m.get('takes') is False else ''}, and her player's jumps take what they jump")
                    continue
                steps.append(Step(tuple((2 * f, 2 * r) for f, r in _ways(m.get("dirs"))), rides=1, may="takes over",
                                  only_unmoved=bool(m.get("first"))))
                again.add(bool(m.get("again")))
            else:
                gaps.append(f"a {name} moves in a way her player does not know ({how})")
        if len(again) > 1:
            gaps.append(f"a {name} jumps again after some of its jumps and not after others")
        kinds[name] = Kind(name, steps=tuple(steps), royal=bool(k.get("royal")),
                           becomes=(str(k["becomes"]),) if k.get("becomes") else (),
                           takes_again=True in again,
                           wins_arriving=any(not e.get("kind") or str(e["kind"]).lower() == name.lower() for e in reach_wins),
                           # As the board engine has it (game.onlyForward): a kind every way of which goes further forward.
                           cannot_go_back=bool(steps) and all(offset[0] > 0 for step in steps for offset in step.offsets),
                           name=name)
    # A draw by so many moves that could each be undone, or by the same position so many times, as the board engine counts
    # them (game.js "count" and "repeats"): each knows a position by what stands where, which pieces have not moved yet and
    # whose turn it is.
    count_to_draw = repeats_to_draw = 0
    for e in course.get("ends") or []:
        when = e.get("when")
        if when in {"count", "repeats"} and e.get("then") == "draws" and int(e.get("n") or 0) > 0:
            if when == "count":
                count_to_draw = int(e["n"])
            else:
                repeats_to_draw = int(e["n"])
            continue
        if e in reach_wins or when == "no moves" or (apart and e in ends_held_apart(course)):
            continue
        if when == "left" and int(e.get("n") or 0) == 0 and e.get("then") == "loses" and stuck and stuck.get("then") == "loses":
            continue  # a side with none left has no move, and loses by that
        gaps.append(f"it ends {when}" + (f" ({e.get('n')})" if e.get("n") is not None else "") + ", which her player has no way to tell")
    if stuck is None:
        gaps.append("a side that cannot move passes its turn, and her player ends the game there")
        no_move = "draw"
    else:
        then = stuck.get("safe") if royal_game and stuck.get("safe") else stuck.get("then")
        no_move = "loses" if then == "loses" else "draw"
        if then not in {"loses", "draws"}:
            gaps.append(f"a side that cannot move {then}, which her player has no way to tell")
    family = Family(name=str(course.get("name") or "a game she made"), rows=int(course["rows"]), columns=int(course["columns"]),
                    kinds=kinds, start=_start(course), takes_first=bool(course.get("must_take")), no_move_unattacked=no_move,
                    count_to_draw=count_to_draw, repeats_to_draw=repeats_to_draw)
    return (None if any(g.startswith(("it is played alone", "pieces are put down")) for g in gaps) else family), gaps


def ends_written_as_terms(course: dict[str, Any]) -> list[dict[str, Any]]:
    """The ends of a course written as floor terms that read back as terms (core/cognition/the_floor_she_stands_on.py)."""
    from core.cognition.the_floor_she_stands_on import read_back

    return [e for e in course.get("ends") or [] if e.get("when") == "holds" and read_back(e.get("term")) is not None]


#: The ends of a course that can be told of a board as it stands, whoever is to move: what a game is held to after each move,
#: apart from her player's rules, where those have no way to say them.
_TOLD_OF_A_BOARD = ("left", "taken", "line", "full")


def ends_held_apart(course: dict[str, Any]) -> list[dict[str, Any]]:
    """The ends of a course her player's rules do not say and a game can be held to after each move, as the board engine
    holds them: so many or fewer left, a kind taken, so many in a row, the board full, and a floor term that reads back."""
    terms = ends_written_as_terms(course)
    return [e for e in course.get("ends") or [] if e.get("when") in _TOLD_OF_A_BOARD or any(e is t for t in terms)]


def reading(family: Family, cells: dict[tuple[int, int], tuple[int, str]], side: int) -> list[list[int]]:
    """The board as ``side`` sees it, as the board engine gives it to an end written as a term (game.reading in
    core/making/pieces/game.js): its rows from its own back row, each square 0 where empty, and the kind's place among the
    course's kinds counted from 1, as it stands for a piece of the side and against it for one of the other. An end's term
    is given this board as it is now and as it began, in that order: written with ``build``, whose names are counted from
    the innermost, its scope is ("first", "now")."""
    names = list(family.kinds)
    rows = range(family.rows) if side == FIRST else range(family.rows - 1, -1, -1)
    return [[0 if (r, c) not in cells else (1 if cells[(r, c)][0] == side else -1) * (names.index(cells[(r, c)][1]) + 1)
             for c in range(family.columns)] for r in rows]


def position_of(family: Family, cells: Iterable[Iterable[Any]], turn: int, moved: Iterable[tuple[int, int]] = ()) -> Position:
    """A position of the board engine (its ``cells``, rows from the top, each None or {k, side, moved}), as her player holds
    one; ``kinds`` named as the course names them, in its order."""
    names = list(family.kinds)
    rows = family.rows
    held: dict[tuple[int, int], tuple[int, str]] = {}
    unmoved: set[tuple[int, int]] = set()
    for r, row in enumerate(cells):
        for c, p in enumerate(row):
            if p:
                square = (rows - 1 - r, c)
                held[square] = (int(p["side"]), names[int(p["k"])])
                if not p.get("moved"):
                    unmoved.add(square)
    return Position(cells=held, turn=turn, unmoved=frozenset(unmoved) - set(moved))


def course_of(family: Family) -> tuple[dict[str, Any] | None, list[str]]:
    """A game she holds as her player does, as a course her board engine makes; and what of it the engine has no way to
    make."""
    gaps: list[str] = []
    named = {frozenset(ways): name for name, ways in DIRS.items()}
    kinds: list[dict[str, Any]] = []
    to_of = {v: k for k, v in _MAY.items()}
    for letter, kind in family.kinds.items():
        moves: list[dict[str, Any]] = []
        for step in kind.steps:
            ways = frozenset(step.offsets)
            unit = all(max(abs(f), abs(r)) == 1 for f, r in step.offsets)
            first = {"first": True} if step.only_unmoved else {}
            if step.leaves_passable or step.takes_in_passing or step.may == "swaps":
                gaps.append(f"a {kind.name or letter} {'swaps with its own' if step.may == 'swaps' else 'is taken in passing'}, "
                            "which the engine has no way to make")
                continue
            if step.may == "takes over":
                halves = frozenset((f // 2, r // 2) for f, r in step.offsets)
                if step.rides == 1 and all(abs(f) in (0, 2) and abs(r) in (0, 2) for f, r in step.offsets) and halves in named:
                    moves.append({"how": "hop", "dirs": named[halves], **({"again": True} if kind.takes_again else {}), **first})
                else:
                    gaps.append(f"a {kind.name or letter} takes over from afar, which the engine has no way to make")
                continue
            to = to_of.get(step.may, "either")
            if unit and ways in named:
                how = {"how": "slide"} if step.rides == 0 else {"how": "step", **({"n": step.rides} if step.rides > 1 else {})}
                moves.append({**how, "dirs": named[ways], "to": to, **first})
            elif step.rides == 1:
                lengths = {tuple(sorted((abs(f), abs(r)))) for f, r in step.offsets}
                a, b = next(iter(lengths))
                if len(lengths) == 1 and ways == frozenset(all_ways((a, b))):
                    moves.append({"how": "leap", "by": [a, b], "to": to, **first})
                else:
                    gaps.append(f"a {kind.name or letter} leaps a way that is not the same each way it turns")
            else:
                gaps.append(f"a {kind.name or letter} goes along lines the engine has no name for")
        kinds.append({"name": kind.name or letter, "moves": moves, **({"royal": True} if kind.royal else {}),
                      **({"becomes": kind.becomes[0]} if kind.becomes else {})})
        if len(kind.becomes) > 1:
            gaps.append(f"a {kind.name or letter} may become any of {len(kind.becomes)} kinds, and the engine makes it one")
        if kind.crosses_with:
            gaps.append(f"a {kind.name or letter} crosses with its partner, which the engine has no way to make")
    by_letter = {letter: kind.name or letter for letter, kind in family.kinds.items()}
    start = [{"kind": by_letter.get(letter, letter), "side": side, "at": [[c, row if side == FIRST else family.rows - 1 - row]]}
             for (row, c), (side, letter) in sorted(family.start.items())]
    ends: list[dict[str, Any]] = [{"when": "reach", "kind": kind.name or letter, "then": "wins"}
                                  for letter, kind in family.kinds.items() if kind.wins_arriving]
    royal = any(kind.royal for kind in family.kinds.values())
    ends.append({"when": "no moves", "then": "loses", **({"safe": "loses" if family.no_move_unattacked == "loses" else "draws"} if royal else {})}
                if royal or family.no_move_unattacked == "loses" else {"when": "no moves", "then": "draws"})
    if family.count_to_draw:
        ends.append({"when": "count", "n": family.count_to_draw, "then": "draws"})
    if family.repeats_to_draw:
        ends.append({"when": "repeats", "n": family.repeats_to_draw, "then": "draws"})
    course = {"columns": family.columns, "rows": family.rows, "sides": 2, "kinds": kinds, "start": start, "adds": [], "ends": ends,
              "must_take": family.takes_first}
    return course, gaps
