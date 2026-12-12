"""Whether a noun can name a thing, read from WordNet (core/language/what_a_word_names.py), and her board reader taking no
noun for a kind of piece that names none."""
from __future__ import annotations

import pytest

from core.language import what_a_word_names as words
from core.making import what_a_board_game_is as board_game

needs_wordnet = pytest.mark.skipif(words._nouns() is None, reason="WordNet is not on this host")


@needs_wordnet
def test_a_noun_none_of_whose_senses_has_a_body_names_no_thing():
    """LIVE 11 December 2026 her board reader gave "ability" as a kind of piece in Russian draughts, and "positioning" in
    Dameo."""
    assert words.can_name_a_thing("ability") is False
    assert words.can_name_a_thing("positioning") is False
    assert [words.can_name_a_thing(w) for w in ("king", "man", "goose", "silver general", "pawn", "dragon")] == [True] * 6


@needs_wordnet
def test_a_noun_wordnet_does_not_have_is_left_unsaid():
    assert words.senses_with_a_body("firz") is None
    assert words.can_name_a_thing("firz") is None


@needs_wordnet
def test_every_sense_is_counted_and_a_name_not_had_whole_is_read_by_its_head():
    with_a_body, senses = words.senses_with_a_body("pawn")
    assert 0 < with_a_body < senses, "a pawn is a piece, and also something left as a pledge"
    assert words.senses_with_a_body("silver general") == words.senses_with_a_body("general")


def test_her_board_reader_asks_nothing_of_a_noun_it_cannot_look_up(monkeypatch):
    monkeypatch.setattr(words, "_nouns", lambda: None)
    words.senses_with_a_body.cache_clear()
    try:
        assert words.can_name_a_thing("ability") is None
    finally:
        words.senses_with_a_body.cache_clear()


def test_her_board_reader_takes_no_noun_that_names_no_thing_for_a_kind(monkeypatch):
    """Whatever her grammar finds doing the moving, a noun her dictionary says names no thing is no kind of piece."""
    monkeypatch.setattr(words, "can_name_a_thing", lambda noun: {"ability": False}.get(noun, True))
    got = board_game._named(board_game._Rules("The ability moves backward. The king moves one square in any direction."))
    if not got:
        pytest.skip("her large English parser is not on this host")
    assert "king" in got and "ability" not in got
