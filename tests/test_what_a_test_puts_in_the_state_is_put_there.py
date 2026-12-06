"""What a test puts into ``t.s`` is put into the program's state, where the program works something out of it with derived
(core/making/frame.js ``throughWhole``), and ``t.s`` reads what derived works out as well.

LIVE 6 December 2026 a plant keeper's tests put plants in ``t.s.houseplants``, and every one of them saw "No houseplants
yet": from 27 November ``t.s`` of any program with derived was a copy, and what a test put in it went nowhere.
"""
from __future__ import annotations

from core.making.trying import page_of
from tests.test_an_app_holds_at_its_edges_and_each_control_acts import _BOOKS, _design
from tests.test_making_programs import _tried

_COUNTED = _BOOKS.replace("  view(s, ui)", "  derived(s) { return { count: s.books.length }; },\n  view(s, ui)")
_TESTS = (
    'test("put", t => { t.s.books = [{ id: 1, title: "Dune", pages: 412 }]; t.expect(t.sees("Dune"), "Dune is not shown");'
    ' t.expect(t.s.count === 1, "count " + t.s.count); t.expect("count" in t.s && JSON.parse(JSON.stringify(t.s)).count === 1, "not whole"); });'
    'test("pushed", t => { t.s.books.push({ id: 2, title: "Emma", pages: 9 }); t.expect(t.s.count === 1, "count " + t.s.count); });'
    'test("worked out", t => { t.expect(t.s.count === 0 && Object.keys(t.s).includes("count"), "count " + t.s.count); });'
)


def test_what_a_test_puts_in_the_state_of_a_program_with_derived_is_put_there(tmp_path):
    got = {r.name: r for r in _tried(page_of(_design(), _COUNTED, tests=_TESTS), tmp_path).rules}
    for name in ("put", "pushed", "worked out"):
        assert got[name].ok, (name, got[name].why)


def test_it_is_so_without_derived_as_well(tmp_path):
    tests = 'test("put", t => { t.s.books = [{ id: 1, title: "Dune", pages: 412 }]; t.expect(t.sees("Dune"), "Dune is not shown"); });'
    got = _tried(page_of(_design(), _BOOKS, tests=tests), tmp_path).rules[0]
    assert got.ok, got.why


def test_a_test_that_reads_what_derived_works_out_reads_what_there_is(tmp_path):
    """A failing test of a total derived works out is not the test's own for reading something the state has not got."""
    tests = 'test("too many", t => { t.s.books = [{ id: 1, title: "Dune", pages: 412 }]; t.expect(t.s.count === 5, "count " + t.s.count); });'
    got = _tried(page_of(_design(), _COUNTED, tests=tests), tmp_path).rules[0]
    assert not got.ok and not got.the_test, got.why
    assert "no such thing" not in got.why and "count 1" in got.why, got.why
