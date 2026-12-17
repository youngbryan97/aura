"""A kind she has seen taken, with the game going on after, is not the kind the game keeps safe.

LIVE 21 November 2026 her record of En Croissant's board had been kept through misreadings since mended: ten moves
taken for refusals, nine of them leaving a pawn open. It held the pawns' kind as the one to keep safe, and she called
nearly every move an attack on it and said she could force a win on her first move.
"""
from __future__ import annotations

from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position

START = {(0, 0): (FIRST, "K"), (1, 0): (FIRST, "P"), (1, 1): (FIRST, "P"),
         (7, 7): (SECOND, "K"), (6, 1): (SECOND, "P"), (6, 2): (SECOND, "P")}


def _learned_wrongly() -> HowThePiecesMove:
    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.refusals, learned.refused_leaving_open = 10, {"P": 10}
    return learned


def test_a_kind_taken_and_played_on_is_not_royal() -> None:
    learned = _learned_wrongly()
    assert learned.royal("P"), "the misread record does make pawns royal"
    position = Position(cells={**START, (2, 1): (SECOND, "P")}, turn=FIRST, unmoved=frozenset(START))
    learned.watched(position, Move((1, 0), (2, 1), taken_at=(2, 1)))
    assert learned.royal("P"), "one capture alone does not say the game went on"
    after = Position(cells={(0, 0): (FIRST, "K"), (2, 1): (FIRST, "P"), (1, 1): (FIRST, "P"), (7, 7): (SECOND, "K"),
                            (6, 1): (SECOND, "P"), (6, 2): (SECOND, "P")}, turn=SECOND, unmoved=frozenset())
    learned.watched(after, Move((6, 2), (5, 2)))
    assert not learned.royal("P")


def test_what_falsified_it_is_kept_for_the_next_game() -> None:
    learned = _learned_wrongly()
    learned.taken_and_played_on["P"] = 1
    back = HowThePiecesMove.from_memory(learned.as_memory())
    assert back is not None and not back.royal("P")


def test_a_kind_she_no_longer_reads_is_nothing_a_piece_becomes() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.becomes = {"P": ["14", "K"]}
    learned.became_at = {"P": {7: {"14": 1, "K": 1}}}  # each seen on the far row
    learned.seen.setdefault("14", {})
    assert learned.family().kinds["P"].becomes == ("K",)


def test_one_misread_take_does_not_unseat_a_kind_kept_safe_hundreds_of_times() -> None:
    """LIVE 29 November 2026 her king had been seen taken with the game going on once, and kept off squares the other
    side could take on 864 times, going onto one 13 times. It was not royal, so nothing was check and nothing pinned."""
    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.kept_off_attacked = {"K": 864, "P": 1256}
    learned.went_onto_attacked = {"K": 13, "P": 3207}
    learned.taken_and_played_on = {"K": 1, "P": 302}
    assert learned.royal("K") and not learned.royal("P")
    assert learned.family().kinds["K"].royal
    # Seen taken as often as a misreading is not, it is not the kind kept safe.
    learned.taken_and_played_on["K"] = 87
    assert not learned.royal("K")


def test_her_points_against_the_other_player_outlive_a_change_in_what_she_keeps_safe() -> None:
    from types import SimpleNamespace

    from core.agency.playing_pieces_by_kind import _Rehearsing
    from core.agency.what_a_kind_is_worth import a_first_rehearsal

    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.kept_off_attacked, learned.went_onto_attacked = {"K": 864}, {"K": 13}
    family = learned.family()
    kept = a_first_rehearsal(family)
    kept.royal, kept.results_vary = [], {"24.0": [0.0, 0.0]}
    kept.on_trial = {"setting": 24.0, "before": [0.0], "after": [], "weights_before": {}}
    holder = SimpleNamespace(rehearsal=kept)
    fresh = _Rehearsing.fitted_to(holder, family)
    assert fresh is not kept and fresh.royal == ["K"]
    assert fresh.results_vary == {"24.0": [0.0, 0.0]} and not fresh.on_trial


def test_practice_between_games_begins_again_where_what_is_kept_safe_changed(monkeypatch) -> None:
    """A round of practice fits her rehearsal to the game as a game does: weights fitted where her king could be taken
    are not practised on where it cannot."""
    import core.agency.how_she_looks_set_by_trying as trying
    import core.agency.practising_between_games as practice
    import core.agency.what_a_kind_is_worth as worth
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.agency.what_a_kind_is_worth import a_first_rehearsal

    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.watched(Position(cells=dict(START), turn=FIRST, unmoved=frozenset(START)), Move((1, 1), (2, 1)))
    learned.kept_off_attacked, learned.went_onto_attacked = {"K": 864}, {"K": 13}
    old = a_first_rehearsal(learned.family())
    old.royal, old.rounds, old.results_vary = [], 9, {"24.0": [0.0, 0.0]}
    monkeypatch.setattr(practice, "_held", lambda name, written: {"rules": learned})
    monkeypatch.setattr(practice, "_HELD", {"kept": {"rules": learned, "looks": None}, "rehearsal": old})
    monkeypatch.setattr(trying, "wants_a_round", lambda rehearsal: False)
    practised = []

    def rehearse(family, start, rehearsal, seed=0, endings=None):
        practised.append(rehearsal)
        return rehearsal

    monkeypatch.setattr(worth, "rehearse", rehearse)
    monkeypatch.setattr(board, "_keep_what_she_learned", lambda *a, **k: None)
    practice._one_rehearsal("a-board", (1, 1))
    assert practised and practised[0] is not old and practised[0].royal == ["K"]
    assert practised[0].rounds == 0 and practised[0].results_vary == {"24.0": [0.0, 0.0]}


def test_the_royal_kind_in_another_look_is_royal_too() -> None:
    """LIVE 29 November 2026 her king, glowing in check, was read as a kind of its own ("7"): kept off attacked squares
    121 times and never onto one, but not royal, for her king was kept off more. In check, her rules held no piece of
    hers in check."""
    learned = HowThePiecesMove.from_the_start(8, 8, START)
    learned.kept_off_attacked = {"K": 914, "G": 121, "P": 1288, "Q": 170, "X": 5}
    learned.went_onto_attacked = {"K": 13, "P": 3267, "Q": 708, "X": 40}
    learned.taken_and_played_on = {"K": 1, "P": 311}
    # The king shows as G where it stands; a pawn becomes a queen on the far row; a misread once made the queen an X.
    learned.becomes = {"K": ["G"], "P": ["Q"], "Q": ["X"]}
    assert learned.royal("K") and learned.royal("G")
    assert not learned.royal("Q") and not learned.royal("X") and not learned.royal("P")
    # A look the royal kind takes that is not kept safe on its own count is not royal by being taken.
    learned.went_onto_attacked["G"] = 40
    assert not learned.royal("G")
