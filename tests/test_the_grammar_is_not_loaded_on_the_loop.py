"""Her parse of English is loaded off the event loop, whoever asks for it first (core/language/english_grammar.py)."""
from __future__ import annotations

import asyncio
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from core.language import english_grammar as grammar

SAID = "Open Notes and write a list"


@pytest.fixture
def a_parser_not_yet_loaded(monkeypatch):
    """A spaCy that keeps which thread loaded it, and a grammar with nothing loaded yet."""
    loaded_on: list[int] = []

    def load(name, disable=()):
        loaded_on.append(threading.get_ident())
        return lambda text: ("parsed", text)

    monkeypatch.setitem(sys.modules, "spacy", types.SimpleNamespace(load=load))
    monkeypatch.setattr(grammar, "_HELD", {})
    grammar._parsed.cache_clear()
    yield loaded_on
    grammar._parsed.cache_clear()


def test_asked_on_the_loop_the_parser_loads_beside_it_and_the_loop_goes_on(a_parser_not_yet_loaded):
    """LIVE 28 November 2026, as she booted, the seeding of her beliefs reached a reader of grammar before the warm-up
    did, and spaCy loaded on the loop: 2290 ms with nothing else moving."""

    async def asked_on_the_loop():
        first = grammar.parse(SAID)
        for _ in range(300):
            if grammar._HELD:
                break
            await asyncio.sleep(0.01)
        return threading.get_ident(), first, grammar.parse(SAID)

    loop_thread, first, then = asyncio.run(asked_on_the_loop())
    assert first is None, "the loop does not wait for the parser to load"
    assert a_parser_not_yet_loaded and loop_thread not in a_parser_not_yet_loaded, "it was loaded on the loop"
    assert then == ("parsed", SAID), "once loaded, the loop is given the parse"


def test_asked_off_the_loop_the_parser_loads_there_and_parses(a_parser_not_yet_loaded):
    assert grammar.parse(SAID) == ("parsed", SAID)
    assert a_parser_not_yet_loaded == [threading.get_ident()]


def test_binding_warmup_loads_each_configured_parser_off_loop(a_parser_not_yet_loaded, monkeypatch):
    from core.language import universal_dependencies

    loaded = []
    monkeypatch.setattr(universal_dependencies, "_HELD", {})
    monkeypatch.setattr(universal_dependencies, "_load_pipeline", lambda: loaded.append(threading.get_ident()) or object())

    async def warm():
        assert grammar.prewarm_binding_grammars() == ()
        assert not loaded
        assert await asyncio.to_thread(grammar.prewarm_binding_grammars) == (grammar.PARSER, grammar.LARGE, grammar.UNIVERSAL)
        assert loaded and threading.get_ident() not in loaded + a_parser_not_yet_loaded
        assert await asyncio.to_thread(grammar.prewarm_binding_grammars) == (grammar.PARSER, grammar.LARGE, grammar.UNIVERSAL)

    asyncio.run(warm())
    assert len(loaded) == 1 and len(a_parser_not_yet_loaded) == 2


def test_loading_an_alternate_keeps_the_ready_parser_available(a_parser_not_yet_loaded, monkeypatch):
    assert grammar.prewarm_english_grammar()
    started = threading.Event()
    release = threading.Event()
    loads = []

    def load(name):
        assert name == grammar.LARGE
        loads.append(name)
        started.set()
        assert release.wait(5)
        return lambda text: ("alternate", text)

    monkeypatch.setattr(sys.modules["spacy"], "load", load)
    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(grammar.whole)
        try:
            assert started.wait(2)
            second = workers.submit(grammar.whole)
            assert workers.submit(grammar.parse, SAID).result(2) == ("parsed", SAID)
        finally:
            release.set()
        assert first.result(2) is second.result(2)
    assert loads == [grammar.LARGE]
