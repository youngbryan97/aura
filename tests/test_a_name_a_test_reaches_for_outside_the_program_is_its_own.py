"""A test that fails on a name it uses and has not made, reached for outside every function of the program, is the test's own
fault (core/making/frame.js): what is thrown from within a function of the program is marked as it passes out of it, and the
program's code runs only in its own functions and what they call.

LIVE 6 December 2026 a cycling log's test, written again by her model, began "constargs = ...". It failed on "args is not
defined", and every mend after it went to the program. Replayed on her 25 kept apps and games, this changed that rule and no
other of 393.
"""
from __future__ import annotations

from core.making.trying import page_of
from tests.test_an_app_holds_at_its_edges_and_each_control_acts import _BOOKS, _design
from tests.test_making_programs import _tried

_TYPO = 'test("a", t => { constargs = [{ id: 1, title: "Dune", pages: 412 }]; t.s.books = args; t.expect(t.sees("Dune"), "Dune is not shown"); });'
_PRESSED = 'test("a", t => { t.type("Title", "Emma"); t.click("Add book"); t.expect(t.sees("Emma"), "Emma is not shown"); });'


def _rule(code: str, tests: str, tmp_path):
    return _tried(page_of(_design(), code, tests=tests), tmp_path).rules[0]


def test_a_name_the_test_reaches_for_and_never_made_is_its_own(tmp_path):
    got = _rule(_BOOKS, _TYPO, tmp_path)
    assert not got.ok and got.the_test, got.why
    assert "args is not defined; the test reaches for args, which it has not made, outside everything the program runs" in got.why, got.why


def test_a_name_the_program_reaches_for_and_never_made_is_the_programs(tmp_path):
    """Pressing a button runs the program's update, and what it reaches for and has not got is the program's to mend."""
    broken = _BOOKS.replace("s.books.push({ id: s.next,", "s.books.push({ id: args.next,")
    got = _rule(broken, _PRESSED, tmp_path)
    assert not got.ok and not got.the_test, got.why
    assert "args is not defined" in got.why and "the test reaches for" not in got.why, got.why


def test_a_name_the_program_reaches_for_in_what_it_shows_is_the_programs(tmp_path):
    """What a test sees is what the program's view makes, run as the test looks."""
    broken = _BOOKS.replace('ui.text(b.title + ", "', 'ui.text(args.title + ", "')
    got = _rule(broken, _PRESSED, tmp_path)
    assert not got.ok and not got.the_test, got.why
