"""A secret typed on a page of hers is never read back from it (core/capabilities/phantom_browser.py).

Until 30 November 2026 her look at a page read the first 80 characters of every field, a password's among them, and its
HTML was handed over as it stood. What she sees of a page is given to her model and kept in her record.
"""
import asyncio
import json

import pytest

from core.capabilities.phantom_browser import _ITS_HTML, PhantomBrowser

#: Made up, and typed only into pages made here.
SECRET = "heron-lantern-7731"

#: Each way a page has of holding a secret, and one field that is none.
PAGE = """<form>
  <label for=who>Name</label><input id=who type=text autocomplete=username>
  <label for=pw>Password</label><input id=pw type=password oninput="this.setAttribute('value', this.value)">
  <input id=bare type=password oninput="this.setAttribute('value', this.value)">
  <label for=code>Code</label><input id=code type=text autocomplete="section-a one-time-code">
  <label for=card>Card</label><input id=card type=text autocomplete=cc-number>
  <input type=password name=pair id=one><input type=password name=pair id=two>
  <button type=button id=show onclick="pw.type='text'">Show</button>
</form>"""
TYPED = ("#pw", "#bare", "#code", "#card", "#one", "#two")


def _on_the_page(looks):
    playwright = pytest.importorskip("playwright.async_api")

    async def go():
        async with playwright.async_playwright() as running:
            try:
                browser = await running.chromium.launch(headless=True)
            except Exception as why:  # noqa: BLE001 - no browser here is a skip, not a failure
                pytest.skip(f"no headless browser here: {why}")
            try:
                page = await browser.new_page()
                await page.set_content(PAGE)
                return await looks(page)
            finally:
                await browser.close()

    return asyncio.run(go())


async def _type_them(page):
    await page.fill("#who", "heron_watcher")
    for field in TYPED:
        await page.fill(field, SECRET)


def test_no_look_at_the_page_holds_it_and_the_fields_are_still_seen():
    async def looks(page):
        await _type_them(page)
        return await page.evaluate(PhantomBrowser._OBSERVE_SCRIPT, 0)

    seen = _on_the_page(looks)
    assert SECRET not in json.dumps(seen)
    secret = [one for one in seen["elements"] if one.get("secret")]
    assert len(secret) == len(TYPED) and all(one["filled"] for one in secret)
    assert [one["value"] for one in seen["elements"] if one.get("value")] == ["heron_watcher"]


def test_an_empty_secret_field_is_seen_to_be_empty():
    seen = _on_the_page(lambda page: page.evaluate(PhantomBrowser._OBSERVE_SCRIPT, 0))
    assert [one["filled"] for one in seen["elements"] if one.get("secret")] == [False] * len(TYPED)


def test_a_field_made_ordinary_after_she_looked_still_holds_a_secret():
    async def looks(page):
        await page.evaluate(PhantomBrowser._OBSERVE_SCRIPT, 0)
        await _type_them(page)
        await page.click("#show")
        assert await page.evaluate("pw.type") == "text"
        return [await page.evaluate(PhantomBrowser._OBSERVE_SCRIPT, 0), (await page.evaluate(_ITS_HTML))["html"]]

    seen, html = _on_the_page(looks)
    assert SECRET not in json.dumps(seen) and SECRET not in html


def test_its_html_holds_the_page_and_none_of_the_secrets():
    async def looks(page):
        await _type_them(page)
        return [(await page.evaluate(_ITS_HTML))["html"], await page.content()]

    html, as_it_stands = _on_the_page(looks)
    assert SECRET in as_it_stands, "the page copies what is typed into its HTML, or this shows nothing"
    assert SECRET not in html
    assert "autocomplete=\"username\"" in html and "<button" in html
