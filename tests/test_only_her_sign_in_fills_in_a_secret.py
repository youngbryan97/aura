"""What decides her next act cannot type into a field that holds a secret (core/capabilities/phantom_browser_interaction.py).
No browser is opened: the page is a stand-in, and what is typed is made up."""
import asyncio
import re
from types import SimpleNamespace

import pytest

from core.capabilities import phantom_browser, phantom_browser_interaction
from core.capabilities.phantom_browser import PhantomBrowser


class _Field:
    def __init__(self, said):
        self.said, self.first = said, self

    async def get_attribute(self, name, timeout=None):
        if isinstance(self.said, Exception):
            raise self.said
        return self.said.get(name)

    async def input_value(self, timeout=None):
        return "heron"


def _types(monkeypatch, said, *, seen=(), selector="#field"):
    """Whether she typed, with nothing else of the browser there."""
    typed = []

    class Keyboard:
        async def type(self, char):
            typed.append(char)

    browser = PhantomBrowser.__new__(PhantomBrowser)
    browser.page = SimpleNamespace(url="https://example.org", keyboard=Keyboard(), locator=lambda _selector: _Field(said))
    browser._secret_fields = frozenset(seen)

    async def nothing(*_args, **_how):
        return True

    for name in ("click", "_human_delay", "_record_interaction"):
        monkeypatch.setattr(browser, name, nothing, raising=False)
    monkeypatch.setattr(browser, "_effective_principal", lambda principal: "owner", raising=False)
    monkeypatch.setattr(phantom_browser_interaction, "show_activity", nothing)
    monkeypatch.setattr(phantom_browser_interaction, "authorize_browser_action",
                        lambda *_args, **_how: SimpleNamespace(allowed=True, reason="", to_dict=dict))
    monkeypatch.setattr(phantom_browser_interaction.random, "uniform", lambda *_range: 0.0)
    did = asyncio.run(browser.type(selector, "heron"))
    assert did is bool(typed)
    return "".join(typed) == "heron"


@pytest.mark.parametrize("said", [
    {"type": "password"}, {"type": "PASSWORD"}, {"type": "text", "autocomplete": "current-password"},
    {"autocomplete": "section-a new-password"}, {"type": "tel", "autocomplete": "one-time-code"}, {"autocomplete": "billing cc-number"},
])
def test_nothing_is_typed_into_a_field_that_says_it_holds_a_secret(monkeypatch, said):
    assert not _types(monkeypatch, said)


def test_nothing_is_typed_into_one_that_held_a_secret_when_it_was_seen(monkeypatch):
    """A "show password" button makes it an ordinary field."""
    assert not _types(monkeypatch, {"type": "text"}, seen={"#field"})
    assert _types(monkeypatch, {"type": "text"}, seen={"#another"})


@pytest.mark.parametrize("said", [{"type": "text", "autocomplete": "username"}, {"type": "search"}, {}, {"autocomplete": "off"},
                                  ValueError("it went away")])
def test_any_other_field_is_typed_into_as_before(monkeypatch, said):
    assert _types(monkeypatch, said)


def test_what_a_page_calls_a_secret_is_the_same_wherever_it_is_told():
    in_the_script = set(re.findall(r"'([a-z-]+)'", re.search(r"new Set\(\[(.*?)\]\)", phantom_browser._HIDDEN_FIELDS).group(1)))
    assert in_the_script == phantom_browser_interaction._SECRET_FIELDS


def test_a_look_at_the_page_keeps_which_fields_hold_a_secret(monkeypatch):
    browser = PhantomBrowser.__new__(PhantomBrowser)
    browser.page, browser._secret_fields = SimpleNamespace(url="https://example.org"), frozenset({"#old"})
    seen = {"elements": [{"selector": "#pw", "secret": True, "filled": False}, {"selector": "#name", "value": "heron"}], "text": ""}

    async def read(*_args, **_how):
        return dict(seen)

    async def nothing(*_args, **_how):
        return None

    monkeypatch.setattr(phantom_browser, "get_page_gateway", lambda: SimpleNamespace(read=read))
    monkeypatch.setattr(phantom_browser, "show_activity", nothing)
    monkeypatch.setattr(phantom_browser, "authorize_browser_action",
                        lambda *_args, **_how: SimpleNamespace(allowed=True, reason="", to_dict=dict))
    monkeypatch.setattr(browser, "_effective_principal", lambda principal: "owner", raising=False)
    asyncio.run(browser.observe())
    assert browser._secret_fields == {"#pw"}
