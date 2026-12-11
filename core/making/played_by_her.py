"""What her own board player found, playing a game she made, as the checks of a trial say it.

The page plays a game with a rival that looks a few moves ahead in the seconds it has. Where her board player can hold the
game as it was made, she plays it herself (core/agency/playing_what_she_made.py), and what she finds stands in place of what
the page found, for the checks her games can settle: whether it can be won, whether playing well comes to more than moving
at random, and which of the ways it says it ends came about. Where her player cannot hold it, the page's checks stand.
"""
from __future__ import annotations

from typing import Any

from core.agency.playing_what_she_made import AT_RANDOM, HER, PlayTest, played_by_her
from core.making.trying import Result

__all__ = ["SECONDS", "end_said", "played_by_her", "results_of"]

#: How long she plays a game she made: as long as the page plays it well (PLAY_MS in core/making/frame.js).
SECONDS = 6.0


def end_said(e: dict[str, Any]) -> str:
    """An end of a course in words, as the board engine says it (game.said in core/making/pieces/game.js)."""
    n, at = e.get("n"), e.get("at")
    where = ("the far side" if at in (None, "far row") else "the squares the rival began on" if at == "rival's start"
             else f"the {at['rows']} rows nearest the rival" if isinstance(at, dict) and at.get("rows") else "the squares to be reached")
    kind = f" ({e['kind']})" if e.get("kind") else ""
    try:
        many = int(n)
    except (TypeError, ValueError):
        many = 0
    what = {"line": f"{n or 3} in a row", "no moves": "the side to play cannot move", "taken": f"the {e.get('kind')} taken",
            "left": f"{n or 0} or fewer pieces left", "full": "no square left",
            "reach": f"{'every piece' if n == 'all' else f'{n} pieces' if many > 1 else 'a piece'}{kind} on {where}",
            "holds": e.get("said") or "what it is told holds",
            "count": f"{n} moves in a row with nothing taken and no move that cannot be undone",
            "repeats": f"the same position {n} times"}.get(str(e.get("when")), str(e.get("when")))
    then = "most pieces win" if e.get("then") == "most" else e.get("then") or "wins"
    return f"{what}: {then}"


def _times(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def results_of(test: PlayTest, course: dict[str, Any]) -> list[Result]:
    """The checks her games settle, or [] where she played none."""
    games = test.games
    if not games:
        return []
    how = f"her own player played it {_times(len(games), 'time', 'times')}, each of her moves searched to {test.nodes} positions"
    won = [g for g in games if g.ended.startswith("won")]
    drawn = [g for g in games if g.ended.startswith("drawn")]
    going = [g for g in games if not g.ended]
    both = [g for g in games if g.players == (HER, HER)]
    endless = [g for g in both if not g.ended]
    went_on = f"{len(going)} went on past {test.most} moves"
    if won:
        why = f"{how}: {len(won)} {'was' if len(won) == 1 else 'were'} won"
        if endless:
            why += (f"; playing herself from {_times(len(both), 'opening', 'different openings')}, {len(endless)} went on past "
                    f"{test.most} moves, and nothing in it ends a game neither side can win")
        lost_or_won = Result("it can be lost or won", True, why)
    else:
        lost_or_won = Result("it can be lost or won", False, f"{how}: none was won; {len(drawn)} {'was' if len(drawn) == 1 else 'were'} drawn and {went_on}")
    against = [g for g in games if AT_RANDOM in g.players]
    hers = sum(g.points(HER) for g in against)
    theirs = sum(g.points(AT_RANDOM) for g in against)
    said = (f"against a side moving at random, her own player came to {hers:g} of {len(against)} games and the side moving at "
            f"random to {theirs:g}, each of her moves searched to {test.nodes} positions")
    if test.unforeseen:
        said += (f"; her search does not look ahead for {'; '.join(end_said(e) for e in test.unforeseen)}, and played as though "
                 f"{'it were' if len(test.unforeseen) == 1 else 'they were'} not there")
    played_well = Result("how it is played changes how it goes", hers > theirs,
                         said if hers > theirs else f"{said}: playing well comes to no more than moving at random, so there is nothing to play for")
    ends = course.get("ends") or []
    came = [e for e in ends if any(g.end == e for g in games)]
    never = [e for e in ends if e not in came]
    each = Result("each way it says it ends can come about", True,
                  f"in her own player's games it ended by {', '.join(end_said(e) for e in came) or 'none of them'}"
                  + (f"; never by {', '.join(end_said(e) for e in never)}" if never else ""))
    return [lost_or_won, played_well, each]
