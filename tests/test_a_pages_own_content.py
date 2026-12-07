"""A page's own content, apart from what stands around it, where its markup says which that is.

LIVE 7 December 2026 a program's download page gave "Skip to content ... Main Navigation Support Documentation
Download" as a step to take: its menu, read as one line with what followed it. Pages here are invented.
"""
from __future__ import annotations

from core.search.page_text import the_page_text

_GUIDE = """<html><head><title>Planning a route | Tidewater Charts</title></head><body>
<header><a href="/">Tidewater Charts</a> <a href="/docs">Documentation</a> <a href="/signup">Sign up</a></header>
<nav><a href="#c">Skip to content</a><ul><li><a href="/a">Install</a></li><li><a href="/b">Routes</a></li></ul></nav>
<main>
  <article>
    <header><h1>Planning a route</h1></header>
    <p>Open the chart view.</p>
    <ol><li>Click Route.</li><li>Pick two ports.</li><li>Press Save.</li></ol>
    <footer>Updated in March.</footer>
  </article>
  <aside>Related: logging a voyage</aside>
</main>
<footer><a href="/privacy">Privacy</a> <a href="/terms">Terms of use</a></footer>
</body></html>"""


def test_a_pages_own_content_is_read_without_its_menus_banner_sidebar_and_footer():
    text, marked = the_page_text(_GUIDE)
    assert marked
    lines = text.splitlines()
    assert lines == ["Planning a route", "Open the chart view.", "Click Route.", "Pick two ports.", "Press Save.",
                     "Updated in March."]
    for around in ("Skip to content", "Sign up", "Documentation", "Privacy", "Related"):
        assert around not in text


def test_a_short_step_is_kept_where_the_page_marked_its_content():
    """Cut by the page's median line, short steps went with the menus; read from its own content, they stay."""
    from core.utils.readable_text import prose_of

    text, _ = the_page_text(_GUIDE)
    assert "Press Save." in text
    assert "Press Save." not in prose_of(text)


def test_a_page_that_marks_nothing_is_read_whole():
    page = "<html><body><div>Home</div><div>Open the chart view, then press Save.</div></body></html>"
    from core.search.page_text import _html_to_text

    assert the_page_text(page) == (_html_to_text(page), False)


def test_a_menu_named_by_its_role_is_left_out():
    page = ('<html><body><div role="navigation"><a href="/x">Skip to content</a></div>'
            "<div><p>Press Save to keep the route.</p></div></body></html>")
    text, marked = the_page_text(page)
    assert marked and text == "Press Save to keep the route."
