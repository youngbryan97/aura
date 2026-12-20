"""A plain-language account of an observed game from its execution measurements."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _count(record: object, field: str) -> int | None:
    value = record.get(field) if isinstance(record, Mapping) else None
    return value if type(value) is int and value >= 0 else None


def observed_board_account(board: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the measured work and the terminal observation of this game."""
    outcome = {"drawn": "draw", "won": "win", "lost": "loss"}.get(board.get("ended"))
    mine, theirs = (_count(board, key) for key in ("moves", "theirs"))
    accepted = _count(board.get("acts"), "done")
    if not outcome or not board.get("read_from_the_window") or not mine or mine != accepted or theirs is None:
        return {}

    report = [
        f"The game ended in a {outcome}. I made {mine:,} confirmed moves and recorded {theirs:,} from the other side.",
    ]
    reaction = []
    appraisal = board.get("ending_appraisal")
    event_id = ""
    if isinstance(appraisal, Mapping) and appraisal.get("ended") == board.get("ended"):
        candidate = appraisal.get("event_id")
        if isinstance(candidate, str):
            event_id = candidate
    if event_id:
        change = appraisal.get("goal_change")
        valence = appraisal.get("valence")
        if type(change) in (int, float) and -1 <= change <= 1:
            if change > 0:
                reaction.append("The result was better than my last recorded estimate for this game.")
            elif change < 0:
                reaction.append("The result was worse than my last recorded estimate for this game.")
        if type(valence) in (int, float) and -1 <= valence <= 1 and valence:
            direction = "favorable" if valence > 0 else "unfavorable"
            reaction.append(f"My appraisal of the ending was {direction}.")
    report.extend(reaction)
    draw = board.get("draw_record")
    if outcome == "draw" and isinstance(draw, Mapping):
        occurrences, limit = (_count(draw, key) for key in ("position_occurrences", "repetition_limit"))
        if occurrences is not None and occurrences > 1:
            repetition = (
                f"In the play I recorded, the final position occurred {occurrences:,} times, "
                "with the same side to move and the same movement rights in my record."
            )
            if limit and occurrences >= limit:
                repetition += " That met the repetition limit I had learned for this board."
            report.append(repetition)
        half_moves, move_limit = (_count(draw, key) for key in ("half_moves", "half_move_limit"))
        if move_limit and half_moves is not None and half_moves >= move_limit:
            report.append(
                f"I had counted {half_moves:,} half-moves since the last capture or irreversible move. "
                "That met the move-count limit I had learned."
            )

    hands = board.get("eyes_and_hands")
    if isinstance(hands, Mapping):
        reads = _count(hands.get("looks"), "n")
        clicks = _count(hands.get("clicks"), "n")
        if reads is not None and clicks is not None:
            report.append(
                f"I read the board from its window and sent moves through the same controls a person uses. "
                f"The measured span included {reads:,} looks at the board and {clicks:,} clicks."
            )

    rules = board.get("rules_checked")
    checked, missing, spurious = (_count(rules, key) for key in ("answers", "missing", "spurious"))
    if checked and missing is not None and spurious is not None:
        report.append(
            f"I used the movement rules I'd learned from the board. In {checked:,} stored checks, my rules "
            f"missed {missing:,} squares the game offered and proposed {spurious:,} it didn’t offer."
        )

    search = board.get("confirmed_search")
    prepared = _count(search, "prepared_moves")
    if prepared and prepared <= mine:
        report.append(f"I played moves I had worked out before the game on {prepared:,} turns.")
    searched, nodes, cache = (_count(search, key) for key in ("moves", "nodes", "table_hits"))
    if searched and searched <= mine and nodes:
        methods = (
            f"I used my own search to compare continuations and choose moves. "
            f"It recorded {nodes:,} visits to positions across {searched:,} confirmed moves."
        )
        if cache and cache <= nodes:
            methods += f" Stored results answered {cache:,} of those visits."
        report.append(methods)
        example = search.get("different_from_short_search")
        if isinstance(example, Mapping):
            move = example.get("move")
            rank, choices, depth = (_count(example, key) for key in ("rank", "moves", "depth"))
            if isinstance(move, str) and move and rank and choices and depth and 1 < rank <= choices:
                report.append(
                    f"For one move, {move}, my shorter calculation ranked it {rank} out of {choices} choices "
                    f"after looking {depth} half-moves ahead. My deeper search supported playing it."
                )

    forecasts = board.get("foresaw")
    if isinstance(forecasts, (list, tuple)) and len(forecasts) == 2:
        predicted, checked = forecasts
        if type(predicted) is int and type(checked) is int and 0 <= predicted <= checked <= theirs and checked:
            report.append(f"I correctly anticipated {predicted:,} of {checked:,} recorded replies from the other side.")

    return {"outcome": outcome, "paragraphs": report, "activity": "game",
            **({"reaction": reaction, "appraisal_event_id": event_id} if reaction else {})}
