"""Her lookups go through her network gateway, to public addresses only: its governance and egress privacy boundary
apply to them as to every request she makes."""
from __future__ import annotations

import asyncio

import pytest

pytestmark = pytest.mark.unit


def test_a_search_is_asked_and_read_through_the_gateway(monkeypatch):
    import core.runtime.network_gateway as network_gateway
    from core.skills import looking_it_up

    asked: list[dict] = []

    class Gateway:
        async def request_async(self, method, url, **kwargs):
            asked.append({"method": method, "url": url, **kwargs})
            page = b"<html><body><p>The answer is to turn the valve twice.</p></body></html>"
            return {"status_code": 200, "content": b"results" if "search" in url else page, "url": url, "ok": True}

    monkeypatch.setattr(network_gateway, "get_network_gateway", lambda: Gateway())
    monkeypatch.setattr(looking_it_up, "ENGINES", [
        ("an engine", "https://search.example/search?q={q}", lambda text: [("Valves", "https://valves.example/how")]),
    ])

    pages = asyncio.run(looking_it_up.search_and_read("how to open a stuck valve", 10.0))

    assert pages and pages[0][:2] == ("Valves", "https://valves.example/how")
    assert "turn the valve twice" in pages[0][2]
    assert [a["url"] for a in asked] == ["https://search.example/search?q=how+to+open+a+stuck+valve",
                                         "https://valves.example/how"]
    for request in asked:
        assert request["public_network_only"] is True and request["read_only"] is True
        assert request["headers"] == looking_it_up._AS_A_BROWSER


def test_an_engine_whose_hits_say_nothing_asked_has_not_answered_and_the_next_is_asked(monkeypatch):
    """LIVE 12 December 2026: one engine answered "MBCBoardView", a name in a program's code, with Microsoft's home
    page, and her lookup read it as what was found."""
    import core.runtime.network_gateway as network_gateway
    from core.skills import looking_it_up

    class Gateway:
        async def request_async(self, method, url, **kwargs):
            return {"status_code": 200, "content": b"<html><body><p>Its board is drawn here.</p></body></html>",
                    "url": url, "ok": True}

    monkeypatch.setattr(network_gateway, "get_network_gateway", lambda: Gateway())
    monkeypatch.setattr(looking_it_up, "ENGINES", [
        ("popular", "https://popular.example/search?q={q}",
         lambda text: [("Microsoft - Official Home Page", "https://www.microsoft.com/en-us/")]),
        ("another", "https://another.example/search?q={q}",
         lambda text: [("Sources/MBCBoardView.mm", "https://code.example/chess/Sources/MBCBoardView.mm")]),
    ])

    pages = asyncio.run(looking_it_up.search_and_read("MBCBoardView", 10.0))

    assert [p[1] for p in pages] == ["https://code.example/chess/Sources/MBCBoardView.mm"]


def test_a_hit_answers_where_its_title_or_address_has_a_word_asked_in_any_script():
    from core.skills.looking_it_up import _answering

    hits = [("Kōnane - Wikipedia", "https://en.wikipedia.org/wiki/K%C5%8Dnane"), ("Weather today", "https://w.example/")]
    assert _answering("What are the rules of Kōnane?", hits) == hits[:1]
    assert _answering("What are the rules?", [("Rules of play", "https://r.example/")]) == [("Rules of play", "https://r.example/")]


def test_a_name_her_english_does_not_know_must_be_in_the_hit():
    """LIVE 12 December 2026 an engine answered "What are the rules of Kōnane?" with a dictionary's page on "rule"."""
    from core.skills.looking_it_up import _answering

    hits = [("RULE | English meaning - Cambridge Dictionary", "https://dictionary.cambridge.org/dictionary/english/rule"),
            ("Kōnane rules", "https://games.example/konane")]
    assert _answering("What are the rules of Kōnane?", hits) == hits[1:]
