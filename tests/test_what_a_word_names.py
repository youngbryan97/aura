"""Whether a noun can name a thing, read from WordNet (core/language/what_a_word_names.py), and her board reader taking no
noun for a kind of piece that names none."""
from __future__ import annotations

import pytest

from core.language import what_a_word_names as words
from core.making import what_a_board_game_is as board_game

needs_wordnet = pytest.mark.skipif(words._nouns() is None, reason="WordNet is not on this host")


def test_a_key_that_sorts_before_every_word_is_not_in_the_index_and_the_search_ends():
    """LIVE 12 December 2026 '"_king' sorted before WordNet's second noun, and the search stepped back into the file's
    header each time it met the first word's line, for 25 minutes."""
    index = b"  1 header of the file\n  2 more of it\n'hood n 1 0 1 0 08000000\n's_gravenhage n 1 0 1 0 08000001\n.22 n 1 0 1 0 08000002\nking n 1 0 1 0 10231515\n"
    nouns = words._Nouns(index, b"")
    read: list[int] = []
    line_at = nouns._line_at

    def counted(at: int) -> tuple[int, bytes]:
        read.append(at)
        assert len(read) < 64, "the search does not end"
        return line_at(at)

    nouns._line_at = counted
    assert [nouns.senses(key) for key in ('"_king', "'hood", "'s_gravenhage", ".22", "king", "zebra", "&")] == [
        [], [8000000], [8000001], [8000002], [10231515], [], []]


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


def test_what_is_opened_opens_and_what_is_written_does_not_write():
    from core.language.what_a_word_names import happens_when_done_to

    assert [happens_when_done_to(verb) for verb in ("open", "sink", "begin", "end", "burn")] == [True] * 5
    assert [happens_when_done_to(verb) for verb in ("write", "kill", "discover", "paint", "build")] == [False] * 5
    assert happens_when_done_to("florble") is None
