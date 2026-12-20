"""Searching a game of pieces that move by their kind: the best move she can find in the time a move is worth.

The search is general game-tree search over the description (core/agency/pieces_by_their_kind.py): alpha-beta deepened
one move at a time, a table of positions already judged, takes followed to the end of a line before a position is
judged, a pass tried to see whether a position is so good the other side cannot answer it, late moves looked at less
deeply. It runs compiled (rust_extensions/aura_board_search) where that is built, and in Python here where it is not;
the two read the same description and make the same moves.

What a position is worth is judged by weights, not by rules: what each kind is worth, how much each of its moves adds,
where it stands, how pressed a royal piece is. Before she has played a game of a family, a kind's worth is what it can
do: the squares it reaches, on average, from each square of an empty board, a far row it may become something better on
counted by what it may become. The weights she measures by playing replace these (core/agency/what_a_kind_is_worth.py).
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field, fields, replace
from itertools import count
from typing import Any

from core.agency import room_for_a_look
from core.agency.pieces_by_their_kind import (
    Family,
    Move,
    Position,
    Square,
    after,
    in_check,
    leaves_its_royal_safe,
    moves,
    outcome,
    possible,
)

logger = logging.getLogger("Aura.SearchingByKind")

__all__ = ["Found", "Weights", "allowed", "described", "first_weights", "placed", "search"]

#: The scale a kind's worth is counted on: the worth of reaching one square.
PER_SQUARE = 25


@dataclass
class Weights:
    """What a position is worth, by its parts, in hundredths of what reaching a square is worth times 4."""

    worth: dict[str, float] = field(default_factory=dict)
    mobility: dict[str, float] = field(default_factory=dict)
    squares: dict[str, list[list[float]]] = field(default_factory=dict)
    tempo: float = 0.0
    royal_pressed: float = 0.0
    #: Per kind, against its side, for each piece of it the other side attacks and its own does not defend
    #: (core/cognition/what_she_cannot_afford_to_lose.py). Nothing until rehearsal measures it.
    exposed: dict[str, float] = field(default_factory=dict)
    #: A second judgement over where each kind stands, learned from what her longer looks found positions worth, added
    #: to the first: its hidden layer's size, per kind a row into it for each square from the mover's side and from the
    #: other side's, and the layer's biases and output. None until rehearsal has earned one.
    learned: dict[str, Any] | None = None
    #: What lies beyond the horizon (the compiled search's BEYOND, core/agency/what_lies_beyond_the_horizon.py): per
    #: quantity, in its order, its worth to the side that has more of it. Nothing until rehearsal earns it.
    beyond: list[float] = field(default_factory=list)
    #: Per kind, as ``squares`` is: what each square adds as the board empties, weighed by the share of the pieces at
    #: the start that are gone. Nothing until rehearsal earns it.
    emptying: dict[str, list[list[float]]] = field(default_factory=dict)
    #: How she searches with them, in the compiled search's habits (its Habits: how far a late move's look is shortened,
    #: how a soft time is spent, whether what one move's search learned of good moves is kept for the next...): those
    #: she has moved from where they were set, the rest as set. How she judges and how she looks are kept together,
    #: because each was measured with the other.
    habits: dict[str, float] = field(default_factory=dict)

    def as_json(self, *, held_by: Any = None) -> str:
        """These weights as the compiled search reads them; with ``held_by``, that search, their learned judgement is
        handed over to it once and given by its key from then on (_layer_held)."""
        # Let the encoder walk the existing tables without a recursive copy.
        given = {item.name: getattr(self, item.name) for item in fields(self)}
        key = _layer_held(held_by, self.learned) if held_by is not None and self.learned else ""
        if key:
            given["learned"] = {"held": key}
        return json.dumps(given, default=asdict)

    def under_other_names(self, names: dict[str, str], *, turned_round: bool = False) -> Weights:
        """These weights for a board that begins as theirs does with each kind called what ``names`` maps it to, seen
        from its other side where ``turned_round``. Each side's squares count rows from its own back row and columns
        from the first side's left, so seen from the other side a kind's squares keep their rows and swap their
        columns. A kind with no name there is left out."""
        def by_name(of: dict[str, Any]) -> dict[str, Any]:
            return {names[kind]: value for kind, value in of.items() if kind in names}

        learned = None
        if self.learned:
            columns = int(self.learned.get("columns") or 0)

            def turned(rows: list[list[float]]) -> list[list[float]]:
                # The learned judgement's squares run row by row in the mover's own frame: seen from the other side,
                # each row's columns swap.
                if not turned_round or not columns:
                    return [list(row) for row in rows]
                return [rows[r * columns + (columns - 1 - c)] for r in range(len(rows) // columns)
                        for c in range(columns)]

            learned = {**self.learned, "own": {k: turned(v) for k, v in by_name(self.learned.get("own", {})).items()},
                       "theirs": {k: turned(v) for k, v in by_name(self.learned.get("theirs", {})).items()}}
            if self.learned.get("around"):
                # How far each piece stands from the royal pieces, in steps: the same from either side of a board.
                learned["around"] = {k: [list(r) for r in v] for k, v in by_name(self.learned["around"]).items()}
            for counted in ("counted_own", "counted_theirs"):
                if self.learned.get(counted):
                    # How many of each kind each side has: the same from either side of a board.
                    learned[counted] = {k: [list(r) for r in v] for k, v in by_name(self.learned[counted]).items()}
            if self.learned.get("zoned") and self.learned.get("zones"):
                # The zones a royal piece stands in, by square, and the rows each adds, turned as the rows above are.
                from core.agency.rows_read_in_zones import rows_renamed

                zones = list(self.learned["zones"])
                squares = len(zones) - 1
                if turned_round and columns:
                    zones = [zones[(q // columns) * columns + (columns - 1 - q % columns)] for q in range(squares)] + [
                        zones[squares]]
                learned["zones"] = zones
                learned["zoned"] = rows_renamed(self.learned["zoned"], names, squares=squares, columns=columns,
                                                turned_round=turned_round)
        return Weights(worth=by_name(self.worth), mobility=by_name(self.mobility),
                       squares={kind: [list(reversed(row)) if turned_round else list(row) for row in table]
                                for kind, table in by_name(self.squares).items()},
                       tempo=self.tempo, royal_pressed=self.royal_pressed, exposed=by_name(self.exposed),
                       learned=learned, beyond=list(self.beyond),
                       emptying={kind: [list(reversed(row)) if turned_round else list(row) for row in table]
                                 for kind, table in by_name(self.emptying).items()},
                       habits=dict(self.habits))


@dataclass
class Found:
    move: Move | None
    score: int
    depth: int
    nodes: int
    line: list[Move]
    mate: bool = False
    ms: int = 0
    by: str = ""
    #: How far the best score moved between the last two depths the search completed: under this, two moves' scores
    #: do not tell them apart.
    unsteady: int = 0
    #: What the search did, where the compiled search says: table hits that settled a position, positions looked at
    #: past the horizon, the furthest ply reached, and each depth completed (depth, score, whether its best move
    #: changed, milliseconds by then, and the share of its positions looked at under its best move).
    accounting: dict[str, Any] = field(default_factory=dict)

    def score_at_depth(self, depth: int) -> int | None:
        """The score of the completed search at this depth."""
        if depth < 1 or depth > self.depth:
            return None
        if depth == self.depth:
            return self.score
        for searched, score, *_rest in self.accounting.get("iterations", ()):
            if searched == depth:
                return int(score)
        return None


def _reached_on_empty(family: Family, letter: str) -> float:
    """How many squares a kind reaches, on average over the squares of an empty board, as the first side."""
    from core.agency.pieces_by_their_kind import FIRST, _reach

    kind = family.kind(letter)
    empty = Position(cells={}, turn=FIRST, unmoved=frozenset())
    total, squares = 0, 0
    for row in range(family.rows):
        for column in range(family.columns):
            square = (row, column)
            lone = Position(cells={square: (FIRST, letter)}, turn=FIRST, unmoved=frozenset())
            reached = {end for end, step, _ in _reach(family, lone, square, FIRST, kind) if step.may != "takes"}
            reached |= {end for end, step, _ in _reach(family, lone, square, FIRST, kind) if step.may == "takes"}
            total += len(reached)
            squares += 1
    del empty
    return total / max(1, squares)


def first_weights(family: Family) -> Weights:
    """Weights from what each kind can do, before any game of the family is played: a kind is worth the squares it
    reaches on an empty board, and a kind that may become another on the far row is worth, besides, its share of the
    best it may become (a share of one over the rows it must cross). A royal piece is not counted: it is never taken."""
    reach = {letter: _reached_on_empty(family, letter) for letter in family.kinds}
    worth: dict[str, float] = {}
    for letter, kind in family.kinds.items():
        if kind.royal:
            worth[letter] = 0.0
            continue
        value = reach[letter]
        if kind.becomes:
            value += max(reach[b] for b in kind.becomes) / max(1, family.rows - 2)
        worth[letter] = round(value * PER_SQUARE, 1)
    # A kind not yet seen to move is worth what the kinds seen are, in the middle: not nothing, which would give it
    # away, and not the most, which would never trade it.
    seen = sorted(w for letter, w in worth.items() if w > 0)
    middle = seen[len(seen) // 2] if seen else PER_SQUARE * 4
    for letter, kind in family.kinds.items():
        if not kind.royal and worth[letter] == 0.0:
            worth[letter] = middle
    mobility = {letter: 0.0 for letter in family.kinds}
    return Weights(worth=worth, mobility=mobility, tempo=0.0)


def described(family: Family) -> str:
    """The family as the compiled search reads it."""
    from core.agency.pieces_by_their_kind import infer_unmoved_home_rows

    kinds = []
    for letter, kind in family.kinds.items():
        kinds.append({
            "letter": letter,
            "steps": [{"offsets": [list(o) for o in s.offsets], "rides": s.rides, "may": s.may,
                       "only_unmoved": s.only_unmoved, "leaves_passable": s.leaves_passable,
                       "takes_in_passing": s.takes_in_passing, "sure": s.sure} for s in kind.steps],
            "royal": kind.royal, "becomes": list(kind.becomes), "cannot_go_back": kind.cannot_go_back,
            "crosses_with": kind.crosses_with, "takes_again": kind.takes_again,
            "wins_arriving": kind.wins_arriving,
        })
    return json.dumps({"rows": family.rows, "columns": family.columns, "kinds": kinds,
                       "count_to_draw": family.count_to_draw, "repeats_to_draw": family.repeats_to_draw,
                       "no_move_unattacked": family.no_move_unattacked, "takes_first": family.takes_first,
                       "start_count": len(family.start),
                       "unmoved_home_rows": [[side, kind, row] for (side, kind), row
                                             in sorted(infer_unmoved_home_rows(family).items())]})


def _used_so_far() -> dict[str, float]:
    """What this process has used: processor time of its own and the system's on its behalf, and the pages of its
    memory it had to wait for. Read either side of a look, they say whether it thought or waited. LIVE 13 December
    2026, two looks seven minutes apart used 12 and 13 cores, and went through 4.0 and 0.3 million positions a second: how
    many searchers she had, which was all that could be asked of them, told nothing."""
    import resource

    from core.runtime import resource_psutil

    used = resource.getrusage(resource.RUSAGE_SELF)
    # And what the whole machine's processors did in the same time, so what else kept them busy is read over the look
    # itself. LIVE 15 December 2026 a figure read off a sampler's last reading and her own of the minute before said
    # 0.0 of 18 cores were kept busy by other work, through turns where another run took a third of the machine.
    try:
        machine = resource_psutil.cpu_times()
        busy = float(machine.user) + float(machine.system) if machine.observation_available else math.nan
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
        busy = math.nan
    return {"own_s": used.ru_utime, "system_s": used.ru_stime, "pages_waited_for": used.ru_minflt + used.ru_majflt,
            "machine_busy_s": busy}


def _position_data(position: Position) -> dict[str, Any]:
    return {"cells": [[r, c, side, letter] for (r, c), (side, letter) in sorted(position.cells.items())],
            "turn": position.turn, "unmoved": [list(sq) for sq in sorted(position.unmoved)],
            "passable": [list(position.passable[0]), list(position.passable[1])] if position.passable else None,
            "count": position.count}


def placed(position: Position, earlier: list[Position] | None = None, wary: int | None = None,
           expected: dict[tuple[Square, Square], float] | None = None) -> str:
    """A position as the compiled search reads it, with the positions before it for counting repeats, the side that
    acts in the world, which does not count on its own unsure ways past its first move, and the moves the other side
    has been seen to make with the share of its moves each was."""
    data = _position_data(position)
    data["history"] = [_position_data(p) for p in (earlier or [])]
    if wary is not None:
        data["wary"] = int(wary)
    if expected:
        data["expected"] = [[a[0], a[1], b[0], b[1], float(share)] for (a, b), share in sorted(expected.items())]
    return json.dumps(data)


def _compiled() -> Any | None:
    try:
        import aura_board_search

        return aura_board_search
    except ImportError:
        return None


def _matching(family: Family, position: Position, found: tuple) -> Move | None:
    """The move of the compiled search's ``found``, which its rules allow. Where two moves share its squares (a piece
    that takes by leaping may go by either way round), the first her own rules allow."""
    fr, fc, tr, tc, becomes = found
    alike = [move for move in possible(family, position)
             if move.start == (fr, fc) and move.end == (tr, tc) and move.becomes == (becomes or "")]
    if len(alike) <= 1:
        return alike[0] if alike else None
    return next((move for move in alike if leaves_its_royal_safe(family, position, move)), None)


#: The rules last written for the compiled search, by the identity of the family itself, kept so that it stays its own.
_DESCRIBED: dict[int, tuple[Family, str]] = {}


def allowed(family: Family, position: Position) -> list[Move]:
    """Every move the side to move may make (core/agency/pieces_by_their_kind.py ``moves``, the same moves in the same
    order), with the compiled search asked which of the possible ones leave their royal safe where it is built.
    MEASURED 12 December 2026, half of the work of a process giving a lesson was asking that in Python, of every
    possible move of every position its games came to."""
    engine = _compiled()
    if engine is None or not hasattr(engine, "legal_moves"):
        return moves(family, position)
    held = _DESCRIBED.get(id(family))
    if held is None or held[0] is not family:
        _DESCRIBED.clear()
        held = _DESCRIBED[id(family)] = (family, described(family))
    safe = {tuple(found) for found in engine.legal_moves(held[1], json.dumps({**_position_data(position), "history": []}))}
    found = possible(family, position)
    squares = [(*move.start, *move.end, move.becomes) for move in found]
    if len(set(squares)) == len(squares):
        return [move for move, at in zip(found, squares, strict=True) if at in safe]
    return [move for move in found if leaves_its_royal_safe(family, position, move)]


def _the_one_left(family: Family, position: Position, move: Move, **how: Any) -> Found:
    """The one move the moves set aside leave, searched as deep as the time allows: the position it leaves, searched
    for the other side, and what that comes to turned round. A search left one move answers at once with where the move
    stands, which is right for a game that offers one move and wrong for a caller who set the rest aside to learn what
    that one is worth: a take stood a piece up before the answer that takes back. LIVE 24 November 2026, two moves
    worked out two moves deep on their time were held against her look by that standing and kept, a bishop for a man
    and a queen for a bishop, and the game was lost by the twentieth move."""
    made = after(family, position, move)
    hers = position.turn
    ended = outcome(family, made)
    if ended:
        won = ended == f"won:{hers}"
        lost = ended.startswith("won:") and not won
        score = (_MATE - 1) if won else (-(_MATE - 1) if lost else 0)
        return Found(move, score, 1, 1, [move], mate=won or lost, by="the one left, ended")
    earlier = [*(how.pop("earlier", None) or []), position]
    if how.get("deepest"):
        # The move made is one ply of the depth asked for.
        how["deepest"] = max(1, int(how["deepest"]) - 1)
    if how.get("at_least") is not None:
        # Worth at least that to her is worth no more than its opposite to them: asked whether it is worth one more.
        how["at_least"] = 1 - int(how["at_least"])
    reply = search(family, made, earlier=earlier, **how)
    accounting = dict(reply.accounting)
    if "iterations" in accounting:
        accounting["iterations"] = [
            (depth + 1, -score, *rest)
            for depth, score, *rest in accounting["iterations"]
        ]
    if "seldepth" in accounting:
        accounting["seldepth"] += 1
    return Found(move, -reply.score, reply.depth + 1, reply.nodes, [move, *reply.line], mate=reply.mate,
                 ms=reply.ms, by=f"the one left, {reply.by}" if reply.by else "the one left", unsteady=reply.unsteady,
                 accounting=accounting)


def search(family: Family, position: Position, *, seconds: float, weights: Weights | None = None,
           earlier: list[Position] | None = None, nodes: int = 0, set_aside: list[Move] | None = None,
           threads: int = 1, wary: int | None = None, soft: float | None = None,
           expected: dict[tuple[Square, Square], float] | None = None, endings: dict | None = None,
           deepest: int = 0, at_least: int | None = None, unhurried: bool = False) -> Found:
    """The best move for the side to move, searched for ``seconds`` (or ``nodes``), leaving out ``set_aside``: moves
    the game has shown are not moves. With ``threads`` above one, that many searchers look at once, sharing what each
    finds (a count of nodes is searched by one). ``wary`` is the side that acts in the world: what its rules hold on
    too little is not counted on past its first move, and the other side's plausible moves are planned against. A plan
    that runs through a move she cannot make is no plan; one that ignores a move they might make is a hope. ``soft``,
    where given, is the time she means to take, ``seconds`` then the most she may: between depths the search stops by
    how likely another depth is to change its answer, longer where its best move keeps changing or its judgement
    falls, sooner where it has held. ``expected``, where given, holds the moves the other side has been seen to make,
    by their squares, with the share of its moves each was: tried early at its turns. ``endings``, where given, are
    small endings worked out to the end (core/agency/what_a_small_ending_comes_to.py): a line that comes into one is
    scored by what it comes to, as far into the look as it is met. ``deepest``, where given, is the last depth looked
    to: a look asked for one depth's score stops once it has it. ``at_least``, where given, asks only whether the score
    reaches it: the score that comes back is a bound, at it or above where it does and below it where it does not. A
    build of the compiled search from before it could be asked that works the score out, which answers it too.
    ``unhurried`` says no clock runs on this look: the ``soft`` time is taken, and given back once the answer is settled."""
    weights = weights or first_weights(family)
    aside = list(set_aside or [])
    if endings and tuple(sorted(position.cells.values())) in endings:
        from core.agency.what_a_small_ending_comes_to import actions_preserving_a_draw

        offered = [move for move in moves(family, position) if move not in aside]
        safe = actions_preserving_a_draw(endings, family, position, offered)
        if len(safe) == 1:
            return Found(safe[0], 0, 0, 0, safe, by="checked non-loss")
        if safe:
            aside.extend(move for move in offered if move not in safe)
    if aside:
        set_apart = {(m.start, m.end, m.becomes) for m in aside}
        left = [m for m in moves(family, position) if (m.start, m.end, m.becomes) not in set_apart]
        if len(left) == 1:
            return _the_one_left(family, position, left[0], seconds=seconds, weights=weights, earlier=earlier,
                                 nodes=nodes, threads=threads, wary=wary, soft=soft, expected=expected,
                                 endings=endings, deepest=deepest, at_least=at_least, unhurried=unhurried)
    engine = _compiled()
    if engine is not None:
        from core.cognition import when_more_thought_changes_the_answer as thought

        # How likely another depth is to change her answer, as her own searches have shown it: a soft time is spent
        # by it. Habits she has set herself are kept over it.
        spends = {} if not soft else (
            thought.kept().as_settled() if unhurried else thought.kept().as_habits(float(soft), float(seconds)))
        if spends:
            weights = replace(weights, habits={**spends, **weights.habits})
        asked = (described(family), placed(position, earlier, wary, expected), weights.as_json(held_by=engine),
                 float(seconds))
        excluded = [(m.start[0], m.start[1], m.end[0], m.end[1], m.becomes) for m in aside]
        threaded = {"threads": int(threads)} if threads > 1 else {}
        timed = {} if nodes else {"hash_mb": room_for_a_look.megabytes_for(float(soft or seconds), int(threads))}
        before = _used_so_far()
        known = _endings_held(engine, family, endings)
        marked = {"asks": int(at_least)} if at_least is not None and _can_be_asked(engine) else {}

        def searched(asked: tuple) -> dict:
            try:
                return engine.search(*asked, nodes=int(nodes), excluded=excluded, **threaded, **timed,
                                     **({"soft": float(soft)} if soft else {}), **({"endings": known} if known else {}),
                                     **({"deepest": int(deepest)} if deepest > 0 else {}), **marked)
            # not a failure: a build of the compiled search from before it took a soft time searches for the time it
            # was meant to take, as a hard one; one from before it could think in threads thinks in one.
            except TypeError:
                asked = (*asked[:3], float(soft or seconds))
                try:
                    return engine.search(*asked, nodes=int(nodes), excluded=excluded, **threaded)
                except TypeError:
                    return engine.search(*asked, nodes=int(nodes), excluded=excluded)

        try:
            result = searched(asked)
        except ValueError as exc:
            # The search holds a few layers, and lets go of the first handed over to take another: where another look
            # handed one over between this one's handing its layer over and asking for it, it is handed over again.
            held = _HELD_LAYERS.pop(id(weights.learned), None) if weights.learned else None
            if held is None or f"no layer is held as {held[1]}" not in str(exc):
                raise
            result = searched((asked[0], asked[1], weights.as_json(held_by=engine), *asked[3:]))
        finally:
            if known.startswith("paged-search:"):
                engine.release_endings(known)
        # A search that found its end stopped for that, and says nothing of how long one takes.
        meant = float(soft) if soft and not result.get("mate") else 0.0
        # One asked only whether a score reaches a mark gives bounds, which say nothing of how a score moves.
        if not marked:
            thought.noted(result.get("iterations") or [], result.get("margin") or 0, meant=meant)
        if timed:
            room_for_a_look.noted(int(result.get("nodes", 0)), int(result.get("qnodes", 0)), int(result.get("ms", 0)),
                                  int(threads))
        if result.get("move") is None:
            return Found(None, 0, 0, int(result.get("nodes", 0)), [], by="compiled")
        line: list[Move] = []
        walk = position
        for step in result.get("line") or []:
            move = _matching(family, walk, tuple(step))
            if move is None:
                break
            line.append(move)
            walk = after(family, walk, move)
        first = line[0] if line else _matching(family, position, tuple(result["move"]))
        return Found(first, int(result["score"]), int(result["depth"]), int(result["nodes"]), line,
                     mate=bool(result.get("mate")), ms=int(result.get("ms", 0)), by="compiled",
                     unsteady=int(result.get("unsteady", 0)),
                     accounting={**{key: result[key] for key in ("tt_hits", "qnodes", "seldepth", "iterations",
                                                                 "margin") if key in result},
                                 "took": {"threads": int(threads), "room_mb": int(timed.get("hash_mb", 0)),
                                          "ms": int(result.get("ms", 0)),
                                          **{key: now - then for (key, now), then in zip(
                                              _used_so_far().items(), before.values(), strict=True)}}})
    return _search_here(family, position, seconds=seconds, weights=weights, set_aside=aside)


def _can_be_asked(engine: Any) -> bool:
    """Whether this build of the compiled search can be asked only if a score reaches a mark."""
    return "asks" in (getattr(engine.search, "__text_signature__", None) or "")


_MATE = 1_000_000

#: The learned judgements the compiled search holds, in this process: by the identity of each one handed over, itself,
#: kept so that its identity stays its own, and its key.
_HELD_LAYERS: dict[int, tuple[dict[str, Any], str]] = {}


def _layer_held(engine: Any, learned: dict[str, Any]) -> str:
    """The key the compiled search holds ``learned`` under, handing it over the first time; "" where the build cannot
    hold one. A learned judgement is never changed once made: what is learned next is another. MEASURED 12 December
    2026, a layer 256 wide took 25 thousandths of a second to write out and 4 to read, at every call of a search that
    takes 3 in a practice game."""
    if not hasattr(engine, "hold_layer"):
        return ""
    held = _HELD_LAYERS.get(id(learned))
    if held is not None:
        return held[1]
    import hashlib

    text = json.dumps(learned)
    key = hashlib.sha1(text.encode()).hexdigest()
    still = set(engine.hold_layer(key, text))
    for one, (_learned, its_key) in list(_HELD_LAYERS.items()):
        if its_key not in still:
            _HELD_LAYERS.pop(one, None)
    _HELD_LAYERS[id(learned)] = (learned, key)
    return key


#: The keys of the endings the compiled search already holds, in this process.
_HELD_ENDINGS: set[str] = set()
_PAGED_SEARCH_IDS = count()


def _endings_held(engine: Any, family: Family, endings: dict | None) -> str:
    """The key the compiled search holds ``endings`` under, those worked out under the rules ``family`` holds now,
    handing them over the first time; "" where there are none or the build cannot hold them."""
    if not endings or not hasattr(engine, "hold_endings"):
        return ""
    from core.agency.what_a_small_ending_comes_to import ending_for_checked_play

    valid = {pieces: ending for pieces, ending in endings.items() if ending_for_checked_play(ending, family) is not None}
    if not valid:
        return ""
    import hashlib

    key = hashlib.sha1(json.dumps(sorted((list(map(list, p)), e.rules) for p, e in valid.items())).encode()).hexdigest()
    paged = any(ending.paged_values is not None for ending in valid.values())
    if paged:
        key = f"paged-search:{next(_PAGED_SEARCH_IDS)}:{key}"
    if key not in _HELD_ENDINGS:
        engine.hold_endings(described(family), key, [([(int(side), str(kind)) for side, kind in ending.named_by or pieces],
                                                       ending.rows, ending.columns, ending.native_values(engine))
                                                      for pieces, ending in valid.items()])
        if not paged:
            _HELD_ENDINGS.add(key)
    return key


def _worth_here(family: Family, position: Position, weights: Weights) -> float:
    score = [0.0, 0.0]
    for _square, (side, letter) in position.cells.items():
        score[side] += weights.worth.get(letter, 0.0)
    return score[position.turn] - score[1 - position.turn]


def _search_here(family: Family, position: Position, *, seconds: float, weights: Weights,
                 set_aside: list[Move] | None = None) -> Found:
    """The same search in Python, slower: alpha-beta deepened move by move, takes followed to quiet."""
    ends_at = time.monotonic() + seconds
    looked = [0]

    def quiet(pos: Position, alpha: float, beta: float, depth: int) -> float:
        looked[0] += 1
        stand = _worth_here(family, pos, weights)
        if stand >= beta or depth <= -6:
            return stand
        alpha = max(alpha, stand)
        for move in moves(family, pos):
            if move.taken_at is None and not move.becomes:
                continue
            value = -quiet(after(family, pos, move), -beta, -alpha, depth - 1)
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return alpha

    def negamax(pos: Position, depth: int, alpha: float, beta: float, ply: int) -> float:
        looked[0] += 1
        if looked[0] % 256 == 0 and time.monotonic() > ends_at:
            raise TimeoutError
        legal = moves(family, pos)
        ended = outcome(family, pos, legal)
        if ended.startswith("won"):
            return -(_MATE - ply)
        if ended:
            return 0.0
        if depth <= 0:
            return quiet(pos, alpha, beta, 0)
        best = -math.inf
        for move in sorted(legal, key=lambda m: m.taken_at is None):
            value = -negamax(after(family, pos, move), depth - 1, -beta, -alpha, ply + 1)
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    aside = {(m.start, m.end, m.becomes) for m in set_aside or []}
    legal = [m for m in moves(family, position) if (m.start, m.end, m.becomes) not in aside]
    if not legal:
        return Found(None, 0, 0, 0, [], by="here")
    chosen, chosen_value, depth_done = legal[0], 0.0, 0
    ordered = list(legal)
    for depth in range(1, 64):
        try:
            alpha, best, best_value = -math.inf, None, -math.inf
            for move in ordered:
                value = -negamax(after(family, position, move), depth - 1, -math.inf, -alpha, 1)
                if value > best_value:
                    best, best_value = move, value
                alpha = max(alpha, value)
        except TimeoutError:
            break
        chosen, chosen_value, depth_done = best, best_value, depth
        ordered = [best, *(m for m in ordered if m != best)]
        if abs(best_value) > _MATE - 1000:
            break
    return Found(chosen, int(chosen_value), depth_done, looked[0], [chosen], mate=abs(chosen_value) > _MATE - 1000,
                 by="here")


def gives_check(family: Family, position: Position, move: Move) -> bool:
    made = after(family, position, move)
    return in_check(family, made, made.turn)
