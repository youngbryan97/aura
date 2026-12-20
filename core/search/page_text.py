"""The readable text of an HTML page: scripts and styles out, block tags as line breaks, short scraps dropped; and the
text of the page's own content, apart from what stands around it, where its markup says which that is."""
from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import urlsplit

__all__ = ["_html_to_text", "observed_page_passages", "the_page_text"]

#: What stands around a page's own content, as ARIA names it: its menus, its banner, its footer, its search, its sidebar.
_AROUND_IT = re.compile(r"^(navigation|banner|contentinfo|search|complementary)$", re.IGNORECASE)


#: Type set above and below the line as plain text writes it. Unicode has these for digits, signs and some letters.
_RAISED = str.maketrans("0123456789+-−=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ")
_LOWERED = str.maketrans("0123456789+-−=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")


def _set_as_shown(match: re.Match[str]) -> str:
    """What a page raises or lowers (``<sup>``, ``<sub>``), written raised or lowered where plain text can write it.
    Read with every other tag as a space, "Gm<sub>1</sub>m<sub>2</sub>/r<sup>2</sup>" was "Gm 1 m 2 / r 2", and a
    subscript could not be told from a power (10 December 2026). What plain text cannot raise, as a footnote's "[1]",
    is its own text, as before."""
    tag, inner = match.group(1).lower(), html.unescape(re.sub(r"(?s)<[^>]+>", "", match.group(2))).strip()
    table = _RAISED if tag == "sup" else _LOWERED
    written = inner.translate(table)
    if inner and all(ch != written_ch for ch, written_ch in zip(inner, written, strict=True)):
        return written
    return f" {inner} "


#: The elements a browser starts a new line for (the HTML standard, 15.3), a table's cells, and an option.
_ON_ITS_OWN_LINE = re.compile(
    r"(?i)</?(?:address|article|aside|blockquote|body|br|caption|center|dd|details|dialog|dir|div|dl|dt|fieldset|figcaption"
    r"|figure|footer|form|h[1-6]|head|header|hgroup|hr|html|legend|li|listing|main|menu|nav|ol|optgroup|option|p|plaintext"
    r"|pre|search|section|summary|table|tbody|td|tfoot|th|thead|title|tr|ul|xmp)\b[^>]*>")
#: Text whose own line breaks are shown: it is set as it was written.
_AS_WRITTEN = re.compile(r"(?is)(<(pre|textarea|listing|xmp|plaintext)\b[^>]*>.*?</\2\s*>)")


def _on_one_line(markup: str) -> str:
    """A page's markup with the breaks between its source's lines as the spaces a browser shows them as. They were read as
    the ends of lines, and a sentence whose markup ran on to the next line of the file was two pieces and no sentence:
    MEASURED 20 December 2026, "Beekeeping (or apiculture, from Latin: apis + culture" and ") is the maintenance of bee
    colonies". Text that is no markup keeps its lines."""
    if _ON_ITS_OWN_LINE.search(markup) is None:
        return markup
    pieces = _AS_WRITTEN.split(markup)
    # split() gives the text between, then the whole element, then its name, over and over.
    return "".join(piece if at % 3 == 1 else re.sub(r"\s+", " ", piece) for at, piece in enumerate(pieces) if at % 3 != 2)


def _html_to_text(raw_html: str) -> str:
    text = re.sub(
        r"(?is)<(script|style|noscript|svg|iframe|canvas).*?>.*?</\1>",
        " ",
        raw_html,
    )
    text = _on_one_line(text)
    text = re.sub(r"(?is)<(sup|sub)\b[^>]*>(.*?)</\1\s*>", _set_as_shown, text)
    text = _ON_ITS_OWN_LINE.sub("\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html.unescape(text)
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]
    lines = [line for line in lines if len(line) >= 3]
    return "\n".join(lines)


def _numbered_as_shown(root: Any) -> bool:
    """Each item of an ordered list under ``root`` begun with the number a browser shows beside it ("3. Click Save."),
    counting from the list's ``start``. Whether any was. Markup says which lists are a sequence; read as text, an
    ordered list was lines like any others, and which of them a procedure begins at was lost."""
    from bs4 import NavigableString

    numbered = False
    for listed in root.find_all("ol"):
        try:
            number = int(listed.get("start") or 1)
        except (TypeError, ValueError):
            number = 1
        for item in listed.find_all("li", recursive=False):
            first = next((text for text in item.find_all(string=True)
                          if type(text) is NavigableString and text.strip()
                          and text.parent.name not in ("script", "style")), None)
            if first is not None:
                first.replace_with(f"{number}. {first.lstrip()}")
                numbered = True
            number += 1
    return numbered


def _headed_as_shown(root: Any) -> bool:
    """Each heading under ``root`` begun with as many "#" as its level ("## Restore a file"), as plain text marks one.
    Whether any was. Markup says which lines name a section; read as text, a heading was a line like any others, and
    one that names what its section's steps do ("Configure Engines") was taken for a step of its own."""
    from bs4 import NavigableString

    headed = False
    for heading in root.find_all(re.compile(r"^h[1-6]$")):
        first = next((text for text in heading.find_all(string=True)
                      if type(text) is NavigableString and text.strip()), None)
        if first is not None:
            first.replace_with(f"{'#' * int(heading.name[1])} {first.lstrip()}")
            headed = True
    return headed


def the_page_text(raw_html: str) -> tuple[str, bool]:
    """The text of a page's own content, and whether its markup said which part that is.

    HTML5 marks a page's own content (``<main>``) and what stands around it (``<nav>``, ``<aside>``, the page's own
    ``<header>`` and ``<footer>``, and their ARIA roles). The text of what stands around it is left out; a header or
    footer of an article or section is the article's, and stays. Where the markup marks neither, the text is the
    whole page's, as ``_html_to_text`` reads it, and False. Either way the items of its ordered lists carry the numbers
    a browser shows beside them (_numbered_as_shown).

    LIVE 7 December 2026 a program's download page gave "Skip to content En Croissant Search K Main Navigation
    Support Documentation Download" as a step to take: its menu, read as one line with what followed it. On the pages
    found for 158 how-to questions across 18 applications, read this way where the markup marks it and as before
    where it does not, the first step that names a control on her screen named the right one 88 times and a wrong
    one 44, against 85 and 44 read as before; weighed with the words as her whole mind weighs them, 91 and 41
    against 90 and 39."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw_html or "", "html.parser")
    # A page's title is shown in the browser's tab, not on the page. LIVE 7 December 2026 a video page held nothing a
    # browser shows but its title, a hidden footer and a copyright line, and its title was read as a step. Of 272 pages
    # fetched for how-to questions, leaving titles out dropped the 21 video pages and a share page's redirect, which
    # fall under what a page must hold to be read, and lost no line but a title from any other.
    titles = soup.find_all("title")
    for title in titles:
        title.decompose()
    raw_html = str(soup) if titles else raw_html
    mains = soup.find_all("main") or soup.find_all(attrs={"role": re.compile(r"^main$", re.IGNORECASE)})
    root = mains[0] if len(mains) == 1 else soup
    around = [*root.find_all(["nav", "aside"]), *root.find_all(attrs={"role": _AROUND_IT})]
    around += [tag for tag in root.find_all(["header", "footer"]) if tag.find_parent(["article", "section"]) is None]
    for tag in around:
        tag.decompose()
    if root is soup and not around:
        numbered, headed = _numbered_as_shown(soup), _headed_as_shown(soup)
        return (_html_to_text(str(soup)) if numbered or headed else _html_to_text(raw_html)), False
    _numbered_as_shown(root)
    _headed_as_shown(root)
    return _html_to_text(str(root)), True


def observed_page_passages(rows: object) -> list[dict[str, Any]]:
    """Read passages with the fetch time, page origin and document digest intact."""
    passages = []
    for row in rows if isinstance(rows, (list, tuple)) else ():
        if not isinstance(row, dict) or row.get("evidence_kind") != "article_body" or row.get("fetched") is not True:
            continue
        when, digest = row.get("fetched_at"), row.get("document_sha256")
        if (type(when) not in (int, float) or not 0.0 < when < float("inf")
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            continue
        if (not isinstance(row.get("url"), str) or not isinstance(row.get("title"), str)
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            continue
        try:
            address = urlsplit(row["url"])
        except ValueError:
            continue
        if address.scheme in ("http", "https") and address.hostname:
            passages.append(row)
    return passages
