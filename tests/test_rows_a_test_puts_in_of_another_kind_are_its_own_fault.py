"""A test that fails after putting rows of another kind into a list is the test's own fault (core/making/frame.js
``rowsOfAnother``): each row has a field nothing the program runs names, and is without a field every row of that list it
begins with has. Where the program reads a row field by field, or a row only adds a field to its own kind, nothing is said.

LIVE 5 December 2026 a reading log's tests put in books with fields no book of its own had, and every mend went to the
program. Her model judged whether the test was wrong; this is a ground she can read for herself.
"""
from __future__ import annotations

from core.making.trying import page_of
from tests.test_an_app_holds_at_its_edges_and_each_control_acts import _BOOKS, _design
from tests.test_making_programs import _tried

_OWN = _BOOKS.replace('books: [], title', 'books: [{ id: 1, title: "Emma", pages: 474 }], title')
_OF_ANOTHER = 'test("a", t => { t.s.books = [{ id: 2, called_it: "Dune", leafcount: 412 }]; t.expect(t.sees("Dune"), "Dune is not shown"); });'
_ITS_OWN = 'test("a", t => { t.s.books = [{ id: 2, title: "Dune", pages: 412 }]; t.expect(t.sees("Dune"), "Dune is not shown"); });'
_COUNTED = _OWN.replace('...s.books.map((b) => ui.text(b.title + ", " + b.pages + " pages"))', 'ui.text(s.books.length + " books")')


def _rule(code: str, tests: str, tmp_path):
    return _tried(page_of(_design(), code, tests=tests), tmp_path).rules[0]


def test_rows_with_fields_the_program_never_names_are_the_tests_fault(tmp_path):
    got = _rule(_OWN, _OF_ANOTHER, tmp_path)
    assert not got.ok and got.the_test, got.why
    assert ("the test puts into books rows with called_it, leafcount, which nothing in the program names, and without title, pages,"
            " which each of its own has") in got.why, got.why


def test_a_field_added_to_a_row_of_its_own_kind_lets_nothing_off(tmp_path):
    got = _rule(_COUNTED, _ITS_OWN.replace("pages: 412 }", "pages: 412, leafcount: 3 }"), tmp_path)
    assert not got.ok and not got.the_test, got.why


def test_with_no_row_of_its_own_in_the_list_nothing_is_said(tmp_path):
    got = _rule(_BOOKS, _OF_ANOTHER, tmp_path)
    assert not got.ok and "nothing in the program names" not in got.why, got.why


def test_rows_of_its_own_kind_that_are_not_shown_are_the_programs_fault(tmp_path):
    got = _rule(_COUNTED, _ITS_OWN, tmp_path)
    assert not got.ok and not got.the_test, got.why
    assert "nothing in the program names" not in got.why, got.why


def test_a_program_that_reads_a_row_field_by_field_names_none_and_is_not_let_off(tmp_path):
    """It shows whatever a row holds, so no field of a row is outside what it reads."""
    every = _OWN.replace('ui.text(b.title + ", " + b.pages + " pages")', 'ui.text(Object.values(b).join(", "))')
    got = _rule(every, _OF_ANOTHER.replace('t.sees("Dune")', 't.sees("Emma")'), tmp_path)
    assert not got.ok and "nothing in the program names" not in got.why, got.why
