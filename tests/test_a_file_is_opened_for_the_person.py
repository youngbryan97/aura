"""Opening a file for the person goes through the governed subprocess gateway, and the gateway lets it through.

Until 1 December 2026 the call did not say what it does with the machine's accelerators. The gateway refuses any call
that does not, so every skill that opened something for the person reported that it could not.
"""
from __future__ import annotations

import asyncio
import subprocess
from types import SimpleNamespace

import pytest

from core.capabilities import opening_for_the_person as opening
from core.runtime import subprocess_gateway

pytestmark = pytest.mark.unit


class _Gateway:
    """The gateway, as far as what it lets through goes, with no process run."""

    def __init__(self) -> None:
        self.ran: list[list[str]] = []

    async def run_async(self, command, **how):
        subprocess_gateway._coerce_accelerator_capability(how.get("accelerator_capability"), source=how["source"])
        self.ran.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")


def test_a_file_is_opened_and_the_gateway_lets_the_call_through(monkeypatch, tmp_path) -> None:
    gateway = _Gateway()
    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", lambda: gateway)
    monkeypatch.setattr(opening, "platform", SimpleNamespace(system=lambda: "Darwin"))
    page = tmp_path / "a page.html"
    page.write_text("<p>hello</p>", encoding="utf-8")
    assert asyncio.run(opening.open_for_the_person(page)) is True
    assert gateway.ran == [["open", str(page)]]


def test_off_a_mac_nothing_is_run(monkeypatch, tmp_path) -> None:
    gateway = _Gateway()
    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", lambda: gateway)
    monkeypatch.setattr(opening, "platform", SimpleNamespace(system=lambda: "Linux"))
    assert asyncio.run(opening.open_for_the_person(tmp_path)) is False and gateway.ran == []
