"""A new kind of page is taken in once, and the move that follows is not worked out again.

LIVE 2026-10-03 03:31-03:36, the psych test from her chat: her reading of the
front page said "Click the 'Open Jungian Type Scales' link", and the decision
after it spent its whole 806-token private channel and 153 seconds on that one
click. On the next page, the test's introduction, no new reading was made at
all, because only a surprise could prompt one, so she decided what to do there
with a plan written for the front page, through the same full channel.

A person takes in a new place, then acts on what they took in. Working things
out belongs to that reading, and to the moments a page does not do what was
expected; the next page of the same form is not a new place.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from core.skills.sovereign_browser import SovereignBrowserSkill


def _page(url: str, elements: list[dict[str, Any]]) -> dict[str, Any]:
    return {"url": url, "title": "t", "text": "words", "elements": elements}


_LINKS = [{"role": "link", "name": f"Test {n}", "selector": f"#l{n}"} for n in range(6)]
_START = [{"role": "button", "name": "Start", "selector": "#start"}]


class _Browser:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._pages = pages
        self.observed = 0

    async def observe(self, **_k: Any) -> dict[str, Any]:
        page = self._pages[min(self.observed, len(self._pages) - 1)]
        self.observed += 1
        return page


@pytest.mark.asyncio
async def test_unknown_page_keeps_action_open_without_asking_language(monkeypatch):
    skill = SovereignBrowserSkill()

    async def forbidden(*_args, **_kwargs):
        pytest.fail("the language path cannot choose the next browser move")

    monkeypatch.setattr(skill, "_understand_page", forbidden)
    monkeypatch.setattr(skill, "_decide_next_actions", forbidden)
    monkeypatch.setattr(skill, "_handle_interact", forbidden)
    monkeypatch.setattr(skill, "_hold_for_reading", lambda _args: asyncio.sleep(0))
    pages = [_page("https://a.example/", _LINKS), _page("https://a.example/test/", _START)]
    result = await skill._handle_pursue(_Browser(pages), None, "use this tool", 2)
    assert result["landed_total"] == 0 and result["completed"] is False
    assert "browser_next_action_unbound" in result["error"]


def test_a_settled_decision_does_not_open_her_private_channel(monkeypatch):
    skill = SovereignBrowserSkill()
    asked: list[dict[str, Any]] = []

    class _Router:
        async def think(self, *_a: Any, **_k: Any) -> str:
            return ""

    monkeypatch.setattr(
        "core.skills.sovereign_browser_understanding.optional_service",
        lambda *names, default=None: _Router() if "llm_router" in names else default,
    )

    async def _no_mind() -> str:
        return ""

    async def _asked(prompt: str, mind: str = "", **kw: Any) -> tuple[str, str]:
        asked.append(kw)
        return '{"actions": [{"index": 0, "type": "click"}], "why": "x", "done": false}', "Cortex"

    monkeypatch.setattr(skill, "_assembled_mind", _no_mind)
    monkeypatch.setattr(skill, "_asked_of_her", _asked)
    page = {"elements": [{"role": "button", "name": "Start", "selector": "#s"}]}
    for settled in (True, False):
        asyncio.run(skill._decide_next_actions("start", page, [], settled=settled))
    assert [kw.get("worked_out_here") for kw in asked] == [False, True]
