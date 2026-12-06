"""A record of a board whose rules hold up worse against what the game has shown than they did goes back as it held.

LIVE 1 December 2026 the kinds on her board were read under new names, and her rules, worth and start were kept under
the shifted names. Her end-of-game check saw it (15 disagreeing squares, then 298, then 969 over 906 answers), and
nothing acted on it: she lost every game until her record was put back by hand. Now each game's rules are checked
against the version kept when her record last held, answer by answer on the answers both can be checked against, and
a record worse than chance explains goes back whole. Rules a little worse after a game, as sound learning leaves them
now and then, are kept.
"""
from __future__ import annotations

import copy
import json
import logging
import random

import core.runtime.what_she_learned as what_she_learned
import core.skills.screen_pursuit_board_of_pieces as board_of_pieces
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import after, moves
from core.agency.what_the_game_showed import Checked, Compared, WhatTheGameShowed
from core.runtime.kept_smaller import as_it_was
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

APP = "A Board"
RECORD = board_of_pieces._her_record(APP)
#: Every kind read under the next kind's name, as her looks named them on 1 December 2026.
SHIFTED = dict(zip("PRNBQK", "RNBQKP", strict=True))


class _Looks:
    def as_memory(self) -> dict:
        return {"kinds": []}


def _learned_from(rules: HowThePiecesMove, games: int, seed: int) -> HowThePiecesMove:
    """Her rules taught by the game's own answers over ``games`` games of random moves: every piece of the side to move
    picked up and offered what the game offers it, and the move made seen to go."""
    rng = random.Random(seed)
    for _ in range(games):
        position = CHESS.the_start()
        for _ply in range(rng.randint(10, 40)):
            legal = moves(CHESS, position)
            if not legal:
                break
            family = rules.family(unseen_go_every_way=True)
            offers: dict = {}
            for move in legal:
                offers.setdefault(move.start, set()).add(move.end)
            for square, (side, _kind) in list(position.cells.items()):
                if side == position.turn:
                    rules.offered(position, square, offers.get(square, set()), family=family)
            move = rng.choice(legal)
            rules.watched(position, move, allowed=True)
            position = after(CHESS, position, move)
    return rules


def _rules() -> HowThePiecesMove:
    rules = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    rules.shown = WhatTheGameShowed()
    return _learned_from(rules, 4, seed=1)


def _as_kept(rules: HowThePiecesMove) -> dict:
    return json.loads(json.dumps(rules.as_memory()))


def _kept_in(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(what_she_learned, "_kept_in", lambda: tmp_path)


def test_two_versions_of_her_rules_are_checked_on_the_answers_both_can_read() -> None:
    rules = _rules()
    without_one_kind = rules.under_other_names({kind: kind for kind in "PRNBK"})
    alone = rules.shown.checked(rules.family())
    shared = rules.shown.checked(rules.family(), also_held_by=without_one_kind.family())
    other = rules.shown.checked(without_one_kind.family(), also_held_by=rules.family())
    assert shared.answers == other.answers < alone.answers


def test_the_chance_of_rules_so_much_worse_is_the_sign_tests() -> None:
    def chance(worse: int, better: int) -> float:
        return Compared(newer=Checked(), older=Checked(), worse=worse, better=better).chance_alike()

    assert chance(0, 0) == 1.0
    assert chance(6, 0) == 1 / 64
    assert chance(2, 2) == 11 / 16
    assert chance(171, 1) < 1e-49


def test_rules_compared_with_themselves_are_no_worse() -> None:
    rules = _rules()
    compared = rules.shown.compared(rules.family(), rules.family())
    assert compared.worse == compared.better == 0 and compared.newer.answers == len(compared.newer.each) > 0


def test_a_copy_kept_as_it_held_is_what_goes_back(monkeypatch, tmp_path) -> None:
    _kept_in(monkeypatch, tmp_path)
    # The app's own record, whose name begins as hers does.
    what_she_learned.remember(APP, {"what": "the app's own"})
    what_she_learned.remember(RECORD, {"rules": {"as": "it held"}})
    what_she_learned.remember_beside(RECORD, "kept-beside", b"as it held")
    assert what_she_learned.keep_as_it_held(RECORD)
    what_she_learned.remember(RECORD, {"rules": {"as": "it broke"}})
    what_she_learned.remember_beside(RECORD, "written-since", b"since")
    assert what_she_learned.put_back_as_it_held(RECORD)
    assert what_she_learned.recall(RECORD) == {"rules": {"as": "it held"}}
    assert what_she_learned.recall_beside(RECORD, "kept-beside") == b"as it held"
    assert what_she_learned.recall_beside(RECORD, "written-since") is None
    # What it held when it was put back is moved aside whole, for whoever has to find out why.
    aside = tmp_path / "as-it-was-when-put-back"
    assert json.loads((aside / f"{what_she_learned.named(RECORD)}.json").read_text())["rules"] == {"as": "it broke"}
    # Kept beside it packed (kept_smaller), and given back exactly.
    assert as_it_was((aside / f"{what_she_learned.named(RECORD)}.written-since").read_bytes()) == b"since"
    # Another record's files are not copied or put back with hers.
    assert sorted(path.name for path in (tmp_path / "as-it-last-held").iterdir() if not path.name.startswith(".")) == [
        "a-board-board-of-pieces.json", "a-board-board-of-pieces.kept-beside"]
    assert what_she_learned.recall(APP) == {"what": "the app's own"}


def test_rules_read_under_shifted_names_put_her_record_back_as_it_last_held(monkeypatch, tmp_path, caplog) -> None:
    _kept_in(monkeypatch, tmp_path)
    rules = _rules()
    assert board_of_pieces._keep_what_she_learned(APP, _Looks(), rules, None) is False
    assert what_she_learned.as_it_held(RECORD)["rules"] == _as_kept(rules)
    what_she_learned.remember_beside(RECORD, "worked-to-the-end", b"written under the shifted names")
    broken = rules.under_other_names(SHIFTED)
    broken.shown = rules.shown
    with caplog.at_level(logging.WARNING):
        assert board_of_pieces._keep_what_she_learned(APP, _Looks(), broken, None) is True
    assert what_she_learned.recall(RECORD)["rules"] == _as_kept(rules)
    assert what_she_learned.recall_beside(RECORD, "worked-to-the-end") is None
    assert "goes back as it last held" in caplog.text


def test_rules_a_little_worse_than_they_last_held_are_kept(monkeypatch, tmp_path) -> None:
    """Over 144 games of rules learning soundly from nothing, the most one-sided game was worse at six answers and
    better at none: a chance of one in 64, kept."""
    _kept_in(monkeypatch, tmp_path)
    rules = _rules()
    board_of_pieces._keep_what_she_learned(APP, _Looks(), rules, None)
    a_little_worse = Compared(newer=Checked(answers=500, missing=7), older=Checked(answers=500, missing=1), worse=6)
    monkeypatch.setattr(board_of_pieces, "_against_how_they_last_held", lambda *_: a_little_worse)
    more = _learned_from(copy.deepcopy(rules), 1, seed=3)
    assert board_of_pieces._keep_what_she_learned(APP, _Looks(), more, None) is False
    assert what_she_learned.recall(RECORD)["rules"] == _as_kept(more)


def test_rules_that_learned_more_are_kept_and_held_from_then_on(monkeypatch, tmp_path) -> None:
    _kept_in(monkeypatch, tmp_path)
    rules = _rules()
    board_of_pieces._keep_what_she_learned(APP, _Looks(), rules, None)
    more = _learned_from(copy.deepcopy(rules), 2, seed=2)
    assert board_of_pieces._keep_what_she_learned(APP, _Looks(), more, None) is False
    assert what_she_learned.recall(RECORD)["rules"] == _as_kept(more)
    assert what_she_learned.as_it_held(RECORD)["rules"] == _as_kept(more)


def test_a_record_never_kept_as_it_held_is_checked_against_itself_as_kept(monkeypatch, tmp_path) -> None:
    _kept_in(monkeypatch, tmp_path)
    rules = _rules()
    what_she_learned.remember(RECORD, {"app": APP, "rules": rules.as_memory()})
    what_she_learned.remember_beside(RECORD, board_of_pieces._SHOWN, rules.shown.as_bytes())
    broken = rules.under_other_names(SHIFTED)
    broken.shown = rules.shown
    assert board_of_pieces._keep_what_she_learned(APP, _Looks(), broken, None) is True
    assert what_she_learned.recall(RECORD)["rules"] == _as_kept(rules)
    # Her record as the last game left it is the copy to go back to from now on.
    assert what_she_learned.as_it_held(RECORD)["rules"] == _as_kept(rules)


def test_rules_as_they_last_held_are_kept_without_another_check_or_copy(monkeypatch, tmp_path) -> None:
    _kept_in(monkeypatch, tmp_path)
    rules = _rules()
    board_of_pieces._keep_what_she_learned(APP, _Looks(), rules, None)
    copied = []
    monkeypatch.setattr(what_she_learned, "keep_as_it_held", copied.append)
    # As a round of practice keeps them, read back from her record.
    again = HowThePiecesMove.from_memory(what_she_learned.recall(RECORD)["rules"])
    again.shown = rules.shown
    assert board_of_pieces._against_how_they_last_held(APP, again) is None
    assert board_of_pieces._keep_what_she_learned(APP, _Looks(), again, None) is False
    assert copied == []
