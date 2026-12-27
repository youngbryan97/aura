"""The TeX she writes is typeset in her chat, and nothing else is.

Her replies on maths are full of TeX, and her chat showed every dollar sign: on
13 November 2026 she answered "How fast does light travel in a vacuum, exactly?"
with "the speed of light ($c$) is fixed at that precise value", and the reply
above it carried "$$ 155 \\times 61 = 9455 $$" as written. The renderer now hands
each span to KaTeX, vendored with her other libraries. These run her renderer in
Node with that KaTeX: what is maths is typeset, and a price, a code block and
TeX KaTeX cannot read stay as she wrote them.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "interface" / "static"

_HARNESS = r"""
const [root, casesJson] = process.argv.slice(1);
global.katex = require(root + '/interface/static/vendor/katex/katex.min.js');
require(root + '/interface/static/chat_reading.js');
const { render } = global.AuraChatReading;
const out = {};
for (const [name, text] of Object.entries(JSON.parse(casesJson))) out[name] = render(text);
process.stdout.write(JSON.stringify(out));
"""


def _render(cases: dict[str, str]) -> dict[str, str]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run([node, "-e", _HARNESS, str(ROOT), json.dumps(cases)], capture_output=True, text=True,
                          timeout=60, check=True)
    return json.loads(done.stdout)


def test_a_checked_polynomial_identity_renders_in_the_chat() -> None:
    from core.cognition.stated_polynomials import asked_about_polynomials

    read = asked_about_polynomials(
        "The sum of input and reserve is ten. The product of input and reserve is sixteen. "
        "What is the sum of the squares of input and reserve?"
    )
    shown = _render({"proof": read.how})["proof"]
    assert "katex-display" in shown and "msg-equation-scroll" in shown and "68" in shown
    assert "input" in shown and "reserve" in shown and "$$" not in shown


def test_the_maths_she_writes_is_typeset() -> None:
    out = _render({
        "inline": "Therefore, the speed of light ($c$) is fixed at that precise value.",
        "display": "Now:\n$$ 155 \\times 61 = 9455 $$\ndone",
        "brackets": "So \\[ \\sum_{k=1}^{30} k^2 = 9455 \\] and \\(n = 30\\).",
        "less_than": "When $a < b$ the order holds.",
    })
    for name, html in out.items():
        assert 'class="katex' in html, name
        assert "$" not in html.replace("&#36;", ""), name
    for name in ("display", "brackets"):
        assert 'class="msg-equation-scroll" role="region" aria-label="Equation" tabindex="0"' in out[name]
        assert 'class="katex-display' in out[name]
    assert 'class="msg-equation-scroll"' not in out["inline"]


def test_what_is_not_maths_stays_as_she_wrote_it() -> None:
    out = _render({
        "price": "It costs $5 and $10 later.",
        "code": "```python\nprint(\"$x$\")\n```",
        "unreadable": "Broken $\\frac{1}{$ here.",
    })
    assert out["price"] == "It costs $5 and $10 later."
    assert 'class="katex' not in out["code"] and "$x$" in out["code"]
    assert 'class="katex' not in out["unreadable"] and "$\\frac{1}{$" in out["unreadable"]


def test_fenced_and_inline_literals_keep_the_same_boundaries_as_the_text() -> None:
    out = _render({
        "inline": "Type `` printf '`$x$`' `` and compare $y$.",
        "fence": "~~~~text\n```\n    $x$ <example>\n~~~\n~~~~~\nThen $y$.",
        "draft": "Type `` unfinished.",
    })
    assert "<code> printf '`$x$`' </code>" in out["inline"]
    assert out["inline"].count('class="katex"') == 1
    assert '<pre><code>```\n    $x$ &lt;example&gt;\n~~~</code></pre>' in out["fence"]
    assert out["fence"].count('class="katex"') == 1
    assert out["draft"] == "Type `` unfinished."


def test_source_links_preserve_valid_addresses_without_printing_them_as_prose() -> None:
    out = _render({
        "source": "**[Glacier & climate](https://example.org/glacier_(study)?id=1&lang=en)**",
        "script": "[Run](javascript:alert(1))",
        "code": "`[Example](https://example.org)`",
        "credentials": "[Source](https://secret@example.org/)",
    })
    assert 'href="https://example.org/glacier_(study)?id=1&amp;lang=en"' in out["source"]
    assert "noopener noreferrer" in out["source"]
    assert ">Glacier &amp; climate</a>" in out["source"]
    assert "[Glacier" not in out["source"]
    for name in ("script", "code", "credentials"):
        assert "<a " not in out[name], name


def test_a_streamed_reply_is_rendered_as_a_finished_one_is() -> None:
    source = (STATIC / "aura.js").read_text(encoding="utf-8")
    stream = source[source.index("function appendStreamChunk("):]
    stream = stream[: stream.index("\n}\n")]
    assert "renderMessageMarkdown(activeStreamContentRaw)" in stream


def test_katex_loads_before_her_chat_renders_anything() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert (STATIC / "vendor" / "katex" / "katex.min.js").is_file()
    katex_at = page.index('src="/static/vendor/katex/katex.min.js"')
    assert katex_at < page.index('src="/static/aura.js"')
    assert "defer" not in page[page.rindex("<script", 0, katex_at):katex_at]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
async def test_a_wide_equation_can_be_read_on_a_narrow_screen(engine: str) -> None:
    playwright = pytest.importorskip("playwright.async_api")
    value = "$$x = " + "+".join(f"a_{{{i}}}" for i in range(30)) + "$$"

    async with playwright.async_playwright() as app:
        try:
            browser = await getattr(app, engine).launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        try:
            page = await browser.new_page(viewport={"width": 390, "height": 620}, has_touch=True)
            await page.route("**/*", lambda route: route.abort())
            await page.set_content('<main id="messages" style="margin:16px;display:flex;flex-direction:column">'
                                   '<div class="msg aura"><div class="msg-content"></div></div></main>')
            await page.add_style_tag(path=STATIC / "vendor/katex/katex.min.css")
            await page.add_style_tag(path=STATIC / "aura.css")
            await page.add_style_tag(path=STATIC / "chat_reading.css")
            await page.add_script_tag(path=STATIC / "vendor/katex/katex.min.js")
            await page.add_script_tag(path=STATIC / "chat_reading.js")
            await page.evaluate("""text => {
                const reading = globalThis.AuraChatReading;
                document.addEventListener('keydown', reading.scrollRegion);
                document.querySelector('.msg-content').innerHTML = reading.render(text);
            }""", "A **checked** identity follows with *one assumption*.\n\n" + value)
            assert await page.locator(".msg-content").evaluate("""p => {
                const bold = getComputedStyle(p.querySelector('strong'));
                const italic = getComputedStyle(p.querySelector('em'));
                const body = getComputedStyle(p);
                return bold.color === body.color && italic.color === body.color
                    && Number(bold.fontWeight) > Number(body.fontWeight)
                    && italic.fontStyle === 'italic' && italic.opacity === '1';
            }""")
            equation = page.get_by_role("region", name="Equation")
            assert await equation.evaluate("node => node.scrollWidth > node.clientWidth")
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            await equation.focus()
            await page.keyboard.press("ArrowRight")
            assert await equation.evaluate("node => node.scrollLeft") > 0
            await page.keyboard.press("ArrowLeft")
            assert await equation.evaluate("node => node.scrollLeft") == 0
        finally:
            await browser.close()
