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
    assert lines == ["# Planning a route", "Open the chart view.", "1. Click Route.", "2. Pick two ports.",
                     "3. Press Save.", "Updated in March."]
    for around in ("Skip to content", "Sign up", "Documentation", "Privacy", "Related"):
        assert around not in text


def test_a_short_step_is_kept_where_the_page_marked_its_content():
    """Cut by the page's median line, short steps went with the menus; read from its own content, they stay."""
    from core.utils.readable_text import prose_of

    text, _ = the_page_text(_GUIDE)
    assert "Press Save." in text
    # Its lines as they read without the marks that say which is a heading.
    assert "Press Save." not in prose_of("\n".join(line.lstrip("# ") for line in text.splitlines()))


def test_a_page_that_marks_nothing_is_read_whole():
    page = "<html><body><div>Home</div><div>Open the chart view, then press Save.</div></body></html>"
    from core.search.page_text import _html_to_text

    assert the_page_text(page) == (_html_to_text(page), False)


def test_a_menu_named_by_its_role_is_left_out():
    page = ('<html><body><div role="navigation"><a href="/x">Skip to content</a></div>'
            "<div><p>Press Save to keep the route.</p></div></body></html>")
    text, marked = the_page_text(page)
    assert marked and text == "Press Save to keep the route."


def test_an_ordered_list_is_read_with_the_numbers_shown_beside_its_items():
    """Markup says which lists are a sequence: an ordered list's items carry their numbers, from its start, as a
    browser shows them, and other lists carry none."""
    page = ("<html><body><main><ol start=\"4\"><li><p>Pick two ports.</p></li><li>Press <b>Save</b>.</li></ol>"
            "<ul><li>Charts are kept for a year.</li></ul></main></body></html>")
    text, _ = the_page_text(page)
    assert text.splitlines() == ["4. Pick two ports.", "5. Press Save .", "Charts are kept for a year."]


def test_a_page_that_marks_nothing_has_its_ordered_lists_numbered_too():
    page = "<html><body><div>Routes</div><ol><li>Click Route.</li><li>Press Save.</li></ol></body></html>"
    text, marked = the_page_text(page)
    assert not marked
    assert text.splitlines()[-2:] == ["1. Click Route.", "2. Press Save."]


def test_a_pages_title_is_shown_in_its_tab_not_on_it():
    """LIVE 7 December 2026 a video page held nothing a browser shows but its title, a hidden footer and a copyright
    line, and its title was read as a step."""
    page = ("<html><head><title>Plot a Course in Tidewater Charts - Videos</title></head>"
            '<body><div><a href="/about">About</a> <a href="/terms">Terms</a></div></body></html>')
    text, marked = the_page_text(page)
    assert not marked
    assert "Plot a Course" not in text
    assert "About" in text
    # Where the page holds its title as its heading as well, the heading stays.
    text, _ = the_page_text(_GUIDE)
    assert text.splitlines()[0] == "# Planning a route" and "Tidewater Charts" not in text


def test_what_a_page_raises_or_lowers_is_written_raised_or_lowered():
    """Read with every other tag as a space, "Gm<sub>1</sub>m<sub>2</sub>/r<sup>2</sup>" was "Gm 1 m 2 / r 2": a
    subscript could not be told from a power, and no page's law of gravitation was read (10 December 2026)."""
    from core.search.page_text import _html_to_text

    assert _html_to_text("<p>F = Gm<sub>1</sub>m<sub>2</sub>/r<sup>2</sup></p>") == "F = Gm₁m₂/r²"
    assert _html_to_text("<p>Water is H<sub>2</sub>O, and 10<sup>-11</sup> is small.</p>") == "Water is H₂O, and 10⁻¹¹ is small."
    # What plain text cannot raise is its own text, as before: a footnote's mark, a word set below the line.
    assert _html_to_text("<p>As shown<sup>[1]</sup> here, v<sub>avg</sub> = d / t</p>") == "As shown [1] here, v avg = d / t"
