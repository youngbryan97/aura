"""Solve a finite two-player game exactly, instead of reasoning about it.

LIVE, 2026-08-22. Given the rules of an invented game — two pieces on a row of
nine squares, move 1, 2 or 3 toward the other, whoever cannot move loses — she
answered "move your piece one square on every turn", at high confidence, and
called it a variant of Nim that the first player always wins. The conclusion
was right by luck and the strategy loses: after moving one, the gap is six,
the opponent moves two, and the position is lost.

The game has 9 squares. Every position can be enumerated and scored in under a
millisecond, and the answer is then not an opinion. This is the same division
of labour as the app builder: the language model turns a description into a
typed spec, and the runtime solves it.

Nothing here knows about squares or pieces. A game is variables with bounds,
moves that change them, and a rule about who loses when nobody can move.

A theorem is tried first (core/reasoning/pile_games.py), and the positions are
gone through where none decides it. Where a game is small enough to go through
as well, both are done, and nothing is said unless they agree.
"""

from __future__ import annotations

import logging
from array import array
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import gcd

from core.reasoning.pile_games import ByTheory, Pile, Take, decided_by_theory

logger = logging.getLogger(__name__)

__all__ = [
    "Variable",
    "Move",
    "GameSpec",
    "Solution",
    "solve_game",
    "describe_solution",
]

#: A game bigger than this is not one a chat turn should enumerate.
_MAX_STATES = 2_000_000
#: The most that is gone through: the positions, times the sizes the moves come in. Here on 29 November 2026 this much
#: took 7.8 s, 8.1 s and 10.6 s in games of two numbers, one and six, and 404 MB at most. The positions alone let through
#: a pile of 2,000,000 with one to a thousand taken, which is hours.
_MOST_GONE_THROUGH = 6_000_000
#: How much is gone through to check what a theorem says: 60,000 took 0.08 s here on 29 November 2026.
_CHECKED_BOTH_WAYS = 60_000


@dataclass(frozen=True, slots=True)
class Variable:
    """One number that describes a position."""

    name: str
    initial: int
    low: int
    high: int


@dataclass(frozen=True, slots=True)
class Move:
    """A change to the position, optionally over a range of sizes.

    `deltas` maps a variable to how much one step of this move changes it.
    `steps` is how many sizes the move comes in: (1, 3) means a player may
    take one, two or three. A move is legal when every variable stays inside
    its bounds afterwards.
    """

    name: str
    deltas: dict[str, int] = field(default_factory=dict)
    steps: tuple[int, int] = (1, 1)


@dataclass(frozen=True, slots=True)
class GameSpec:
    """A finite, deterministic, perfect-information game for two players."""

    title: str
    variables: tuple[Variable, ...]
    moves: tuple[Move, ...]
    #: True when a player with no legal move loses. False when they win.
    stuck_loses: bool = True

    def start(self) -> tuple[int, ...]:
        return tuple(item.initial for item in self.variables)

    def bounds(self) -> tuple[tuple[int, int], ...]:
        return tuple((item.low, item.high) for item in self.variables)

    def size(self) -> int:
        total = 1
        for low, high in self.bounds():
            total *= max(0, high - low + 1)
        return total

    def to_go_through(self) -> int:
        """How much there is to go through: the positions, times the sizes the moves come in."""
        steps = (_steps(self, move) for move in self.moves)
        return self.size() * sum(max(0, span.stop - span.start) for span in steps)

    def is_too_large(self) -> bool:
        """Whether it is more than may be gone through. A theorem may still decide it."""
        reduced, _ = _reachable_coordinates(self)
        return _too_large(reduced)

    def problems(self) -> tuple[str, ...]:
        """What makes no sense in it, and none where it is a game, however large."""
        found: list[str] = []
        names = {item.name for item in self.variables}
        if not self.variables:
            found.append("the game has no position to describe")
        if len(names) != len(self.variables):
            found.append("position variables need distinct names")
        for item in self.variables:
            if not item.low <= item.initial <= item.high:
                found.append(f"{item.name} starts outside its own bounds")
            if item.low > item.high:
                found.append(f"{item.name} has an empty range")
        for move in self.moves:
            if not move.deltas:
                found.append(f"move {move.name} changes nothing")
            for target in move.deltas:
                if target not in names:
                    found.append(f"move {move.name} changes unknown {target}")
            low, high = move.steps
            if low < 1 or high < low:
                found.append(f"move {move.name} has an impossible step range")
        if not self.moves:
            found.append("the game has no moves")
        return tuple(dict.fromkeys(found))


@dataclass(frozen=True, slots=True)
class Solution:
    """Who wins from the opening position, and how."""

    first_player_wins: bool
    winning_moves: tuple[tuple[str, int], ...] = ()
    losing_positions: tuple[tuple[int, ...], ...] = ()
    positions_examined: int = 0
    invariant: str = ""
    #: Neither player can force a win: each can keep the other from it for ever.
    drawn: bool = False
    #: What a theorem says of it, where one decides it. Where that is all there is, no position was gone through, and
    #: `winning_moves` has one size of each run of winning sizes: every one is in `by_theory.winning`.
    by_theory: ByTheory | None = None


def _legal_moves(spec: GameSpec, state: tuple[int, ...]) -> list[tuple[str, int, tuple[int, ...]]]:
    """Every (move name, step size, resulting position) available here."""
    index = {item.name: position for position, item in enumerate(spec.variables)}
    bounds = spec.bounds()
    out: list[tuple[str, int, tuple[int, ...]]] = []
    for move in spec.moves:
        low, high = move.steps
        for name, delta in move.deltas.items():
            axis = index[name]
            floor, ceiling = bounds[axis]
            if delta > 0:
                high = min(high, (ceiling - state[axis]) // delta)
            elif delta < 0:
                high = min(high, (state[axis] - floor) // -delta)
        # A zero change has the same one legal step as in _steps.
        if not any(move.deltas.values()):
            high = low
        for step in range(low, high + 1):
            after = list(state)
            for name, delta in move.deltas.items():
                after[index[name]] += delta * step
            out.append((move.name, step, tuple(after)))
    return out


def _steps(spec: GameSpec, move: Move) -> range:
    """The sizes of ``move`` that could be legal anywhere: none larger than carries a number across its whole range."""
    low, high = move.steps
    widths = {item.name: item.high - item.low for item in spec.variables}
    most = min((widths[name] // abs(delta) for name, delta in move.deltas.items() if delta), default=low)
    return range(low, min(high, most) + 1)


def _reachable_coordinates(spec: GameSpec) -> tuple[GameSpec, tuple[tuple[int | None, int], ...]]:
    """Use only coordinate differences the moves can produce from the start."""
    moves = []
    for move in spec.moves:
        steps = _steps(spec, move)
        if steps.start >= steps.stop:
            continue
        factor = steps.start if steps.start + 1 == steps.stop else 1
        moves.append(Move(move.name, {name: by * factor for name, by in move.deltas.items()},
                          (steps.start, steps.stop - 1) if factor == 1 else (1, 1)))

    domains: list[tuple[int, int]] = []
    profiles: dict[tuple[int, ...], int] = {}
    lift = []
    for variable in spec.variables:
        signature = tuple(move.deltas.get(variable.name, 0) for move in moves)
        scale = gcd(*signature)
        if scale == 0:
            lift.append((None, 0))
            continue
        # Co-moving coordinates share one normalized displacement. Reversing
        # the sign lets coupled axes increase and decrease together as well.
        opposite = next(by for by in signature if by) < 0
        if opposite:
            scale = -scale
        profile = tuple(by // scale for by in signature)
        low, high = variable.low - variable.initial, variable.high - variable.initial
        if opposite:
            low, high = -high, -low
        low, high = -(-low // abs(scale)), high // abs(scale)
        if min(profile) >= 0:
            low = 0
        if max(profile) <= 0:
            high = 0
        axis = profiles.setdefault(profile, len(profiles))
        if axis == len(domains):
            domains.append((low, high))
        else:
            prior_low, prior_high = domains[axis]
            domains[axis] = max(low, prior_low), min(high, prior_high)
        lift.append((axis, scale))

    variables = tuple(Variable(str(axis), 0, low, high) for axis, (low, high) in enumerate(domains))
    reduced = tuple(
        Move(move.name, {str(axis): profile[i] for profile, axis in profiles.items() if profile[i]}, move.steps)
        for i, move in enumerate(moves)
    )
    return GameSpec(spec.title, variables, reduced, spec.stuck_loses), tuple(lift)


def _too_large(spec: GameSpec) -> bool:
    return spec.size() > _MAX_STATES or spec.to_go_through() > _MOST_GONE_THROUGH


def _outcomes(spec: GameSpec) -> tuple[dict[tuple[int, ...], bool], int]:
    """Whether the player to move wins, for each position that can be reached and is decided, and how many can be
    reached. One that can be reached and is not here is neither's: each can keep the other from winning for ever.

    Worked out backward from where the game ends. A position is won where some move leaves the other a lost one, and
    lost where every move leaves the other a won one, so each is settled only by what is settled already. Going forward
    instead, a position met again on the way to itself has no value yet. Until 29 November 2026 it was taken for lost,
    and a game nobody could win was told as won by the second player. Where each move came from is worked out when it
    is wanted and not kept, and a position is one whole number, so the largest game there may be is small in memory.
    """
    bounds = spec.bounds()
    strides, size = [], 1
    for low, high in bounds:
        strides.append(size)
        size *= high - low + 1
    index = {item.name: place for place, item in enumerate(spec.variables)}
    changes = set()
    for move in spec.moves:
        for step in _steps(spec, move):
            change = [0] * len(bounds)
            for name, delta in move.deltas.items():
                change[index[name]] += delta * step
            changes.add((tuple(change), sum(c * stride for c, stride in zip(change, strides, strict=True))))

    def position(code: int) -> tuple[int, ...]:
        return tuple(low + code // stride % (high - low + 1) for (low, high), stride in zip(bounds, strides, strict=True))

    def inside(values: Iterable[int]) -> bool:
        return all(low <= value <= high for value, (low, high) in zip(values, bounds, strict=True))

    start = sum((value - low) * stride for value, (low, _), stride in zip(spec.start(), bounds, strides, strict=True))
    reached, moves_left = bytearray(size), array("Q", bytes(8 * size))
    reached[start] = 1
    to_read, ends, count = [start], [], 0
    while to_read:
        code = to_read.pop()
        count += 1
        here = position(code)
        for change, offset in changes:
            if inside(value + by for value, by in zip(here, change, strict=True)):
                moves_left[code] += 1
                if not reached[code + offset]:
                    reached[code + offset] = 1
                    to_read.append(code + offset)
        if not moves_left[code]:
            ends.append(code)

    won, lost = 1, 2
    settled = bytearray(size)
    for code in ends:
        settled[code] = lost if spec.stuck_loses else won
    to_tell = deque(ends)
    while to_tell:
        code = to_tell.popleft()
        here = position(code)
        for change, offset in changes:
            earlier = code - offset
            if not inside(value - by for value, by in zip(here, change, strict=True)) or not reached[earlier] or settled[earlier]:
                continue
            if settled[code] == lost:
                settled[earlier] = won
            else:
                moves_left[earlier] -= 1
                if moves_left[earlier]:
                    continue
                settled[earlier] = lost
            to_tell.append(earlier)
    return {position(code): settled[code] == won for code in range(size) if settled[code]}, count


def _piles(spec: GameSpec) -> list[Pile] | None:
    """The game as piles taken from one at a time; None where a move changes several numbers or none, or where a number
    can go both ways."""
    takes: dict[str, list[Take]] = {item.name: [] for item in spec.variables}
    ways: dict[str, int] = {}
    for move in spec.moves:
        changed = [(name, delta) for name, delta in move.deltas.items() if delta]
        if len(changed) != 1:
            return None
        name, delta = changed[0]
        if ways.setdefault(name, delta) * delta < 0:
            return None
        takes[name].append(Take(move.name, abs(delta), *move.steps))
    piles = []
    for item in spec.variables:
        if ways.get(item.name, -1) < 0:
            piles.append(Pile(item.name if not item.low else f"({item.name} - {item.low})", item.initial - item.low, tuple(takes[item.name])))
        else:
            piles.append(Pile(f"({item.high} - {item.name})", item.high - item.initial, tuple(takes[item.name])))
    return piles


def solve_game(spec: GameSpec) -> Solution | None:
    """Who wins, by theory where a theorem decides it, and otherwise by scoring every reachable position. None where
    neither can be done, or where both were and they disagree."""
    if spec.problems():
        return None
    reduced, lift = _reachable_coordinates(spec)
    piles = _piles(spec)
    theory = decided_by_theory(piles, stuck_loses=spec.stuck_loses) if piles is not None else None
    if theory is not None and reduced.to_go_through() > _CHECKED_BOTH_WAYS:
        return Solution(theory.first_player_wins, tuple((name, fewest) for name, fewest, _ in theory.winning), by_theory=theory)
    if _too_large(reduced):
        return None
    called, reached = _outcomes(reduced)
    start = spec.start()
    wins = {
        tuple(origin if axis is None else origin + scale * state[axis]
              for origin, (axis, scale) in zip(start, lift, strict=True)): won
        for state, won in called.items()
    }
    winning = tuple((name, step) for name, step, after in _legal_moves(spec, start) if wins.get(after) is False)
    if theory is not None:
        said = {(name, step) for name, fewest, most in theory.winning for step in range(fewest, most + 1)}
        if wins.get(start) is not theory.first_player_wins or said != set(winning):
            logger.error("A game of %d numbers was decided one way by theory and another by going through it.", len(spec.variables))
            return None
    return Solution(
        first_player_wins=wins.get(start, False),
        drawn=start not in wins,
        by_theory=theory,
        winning_moves=winning,
        losing_positions=tuple(sorted(state for state, won in wins.items() if not won)),
        positions_examined=reached,
        # A rule for who loses is told only where every position is won or lost.
        invariant=_invariant(spec, wins) if len(wins) == reached else "",
    )


def _invariant(spec: GameSpec, scored: dict[tuple[int, ...], bool]) -> str:
    """A rule covering every losing position, proposed and then checked.

    Subtraction games have a modular answer — lose exactly when the quantity
    that shrinks is a multiple of something. The period is proposed from the
    losing positions and then verified against every position enumerated: a
    winning position sharing the residue refutes it. Two samples are enough to
    propose with, because the proof is the check over the whole space rather
    than the size of the sample.
    """
    losing = sorted(state for state, value in scored.items() if not value)
    if len(losing) < 2 or not spec.variables:
        return ""
    for index, variable in enumerate(spec.variables):
        values = sorted({state[index] for state in losing})
        if len(values) < 2:
            continue
        gaps = {second - first for first, second in zip(values, values[1:])}
        if len(gaps) != 1:
            continue
        period = gaps.pop()
        if period < 2:
            continue
        residue = values[0] % period
        # The check: every position in the whole enumerated space must agree.
        if any(
            (state[index] % period == residue) != (not wins_here)
            for state, wins_here in scored.items()
        ):
            continue
        return (
            f"lose exactly when {variable.name} is a multiple of {period}"
            if residue == 0
            else f"lose exactly when {variable.name} leaves {residue} on division by {period}"
        )
    return ""


def describe_solution(spec: GameSpec, solution: Solution | None) -> str:
    """The answer as a sentence, or "" when there is nothing solved."""
    if solution is None:
        return ""
    if solution.drawn:
        return f"Neither player can force a win: each can keep the other from it ({solution.positions_examined} positions checked)."
    who = "The player who moves first wins" if solution.first_player_wins else (
        "The player who moves second wins"
    )
    if solution.by_theory is not None and not solution.positions_examined:
        runs = [f"{name} by {fewest}" if fewest == most else f"{name} by anything from {fewest} to {most}"
                for name, fewest, most in solution.by_theory.winning]
        return "\n".join([f"{who}, with perfect play, worked out by theory: {solution.by_theory.why}.",
                          *([f"Winning first move: {', or '.join(runs)}."] if runs else [])])
    lines = [f"{who}, with perfect play ({solution.positions_examined} positions checked)."]
    if solution.winning_moves:
        best = solution.winning_moves[0]
        named = (
            f"{best[0]} by {best[1]}" if best[1] != 1 or best[0] != "move" else best[0]
        )
        others = len(solution.winning_moves) - 1
        lines.append(
            f"Winning first move: {named}"
            + (f" (and {others} other{'s' if others != 1 else ''} that also win)." if others else ".")
        )
    elif solution.first_player_wins:
        lines.append("No opening move wins outright.")
    if solution.invariant:
        # Name the positions as well as the pattern. The pattern is stated in
        # whatever the spec called the quantity, and "leaves 1 on division by
        # 4" is unreadable without knowing what the quantity counts; the
        # positions themselves are checkable against the rules as written.
        losing = [
            state[0] for state in solution.losing_positions[:6] if len(state) == 1
        ]
        where = (
            f" — that is {', '.join(str(value) for value in sorted(losing))}"
            if losing
            else ""
        )
        lines.append(
            f"The rule: {solution.invariant}{where}. Leave your opponent there every turn."
        )
    return "\n".join(lines)
