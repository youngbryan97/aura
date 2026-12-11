"""The floor run in a page (core/making/pieces/floor.js) is her mind's floor (core/cognition/the_floor_she_stands_on.py), step
for step: every term up to a size, and terms that call themselves, give the same in both, are stuck in both, or run out in
both at the same step.

A rule, a condition or a sum she writes as a floor term is then what it is wherever it runs: checked in her mind before a page
is made, and run in the page she made.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from core.cognition import the_floor_she_stands_on as floor
from core.cognition.the_floor_she_stands_on import (
    FST,
    IF,
    ISPAIR,
    MINUS,
    PLUS,
    SAME,
    SND,
    A,
    L,
    N,
    V,
    Y,
)
from core.making import pieces

FUEL = 400
GIVEN = (3, floor.from_list([1, 2]))


def _plain(value: Any) -> Any:
    """What a floor value is, as the page's ``floor.plain`` says it."""
    if value is floor.NOTHING:
        return None
    if isinstance(value, floor.Closure):
        return "a function"
    if not isinstance(value, floor.Pair):
        return value
    out, at = [], value
    while isinstance(at, floor.Pair):
        out.append(_plain(at.first))
        at = at.second
    return out if at is floor.NOTHING else [_plain(value.first), _plain(value.second)]


def _in_her_mind(code: floor.Code) -> Any:
    try:
        return _plain(floor.run(code, GIVEN, fuel=FUEL))
    except floor.OutOfFuel:
        return "out of fuel"
    except floor.Stuck:
        return "stuck"


def _in_a_page(terms: list[dict[str, Any]]) -> list[Any]:
    api = pytest.importorskip("playwright.async_api")
    script = ("(terms) => { " + pieces.bundle(["floor"]) + "\n return terms.map((term) => { try { return floor.plain(floor.run(term, "
              f"[3, floor.value([1, 2])], {FUEL})); }} catch (e) {{ return e.floor || String(e); }} }}); }}")

    async def run() -> list[Any]:
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                page = await browser.new_page()
                return await page.evaluate(script, terms)
            finally:
                await browser.close()

    return asyncio.run(run())


def _recursive_terms() -> list[floor.Code]:
    """Terms that call themselves: the sum of a list, how long it is, a count down, and one that never stops."""
    total = Y("me", L("xs", IF(ISPAIR(V("xs")), PLUS(FST(V("xs")), A(V("me"), SND(V("xs")))), N(0))))
    length = Y("me", L("xs", IF(ISPAIR(V("xs")), PLUS(N(1), A(V("me"), SND(V("xs")))), N(0))))
    down = Y("me", L("n", IF(SAME(V("n"), N(0)), N(0), A(V("me"), MINUS(V("n"), N(1))))))
    forever = Y("me", L("n", A(V("me"), V("n"))))
    return [floor.build(A(total, floor.QUOTE(floor.Code("nothing")))), floor.build(A(length, V("given")), ("given",)),
            floor.build(A(down, N(40))), floor.build(A(forever, N(1))), floor.build(A(total, V("xs")), ("xs",)),
            floor.Code("of", (floor.build(total), floor.Code("the one it was given", value=1))), floor.build(A(down, N(3)))]


def test_the_page_runs_the_same_floor_as_her_mind():
    held = pieces.pieces()["floor"]
    assert held.checks and "SIGNATURE" in held.code
    terms = [*floor.every_code(4, variables=2, constants=(0, 1, 2, -3)), *_recursive_terms()]
    mind = [_in_her_mind(code) for code in terms]
    assert {"stuck", "out of fuel"} <= {str(m) for m in mind}, "the terms reach every way a run can end"
    page = _in_a_page([floor.written_down(code) for code in terms])
    differ = [(repr(code), m, p) for code, m, p in zip(terms, mind, page, strict=True) if json.dumps(m) != json.dumps(p)]
    assert not differ, f"{len(differ)} of {len(terms)} differ, first {differ[:3]}"


def test_the_heads_are_her_minds_in_her_minds_order():
    code = pieces.pieces()["floor"].code
    start = code.index("const SIGNATURE = ") + len("const SIGNATURE = ")
    assert json.loads(code[start:code.index("];", start) + 1]) == list(floor.SIGNATURE)
