"""A document saved as a file and opened again is the document that was saved, and a reader that is not hers finds what is in it.

Found on 23 December 2026 on the word processor she built in October. Its 44
checks all held, and a .docx it saved held no picture, link, highlight,
indent or line spacing; one of the Mac's two readers showed no bold in it.
The checks looked in a saved file for its words and nothing else.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import zipfile

import pytest

from core.rebuilding.the_program_as_built import Part, ProgramAsBuilt

_WORK = """
const page = app.make("div", {class: "page", contenteditable: "true", "aria-label": "Document"});
page.style.cssText = "font: 16px/1.5 Georgia, serif"; app.work.append(page); app.doc = page;
"""
_DOCUMENT = """<h1>Harbour log</h1><p>Plain, <b>heavy</b>, <i>slanted</i>, <u>ruled</u>, <u><b>both</b></u>, <s>struck</s>, <span style="color:#c00000">red</span>,
<span style="background-color:#ffff00">marked</span>, <span style="font-size:24pt">large</span>, <span style="font-family:Arial">plain-faced</span>, x<sup>2</sup> and H<sub>2</sub>O,
Café — “naïve” {braces} a\\b 日本 😀, <a href="https://example.org/tide?a=1&amp;b=2">tide table</a>.</p>
<p style="margin-left:48px">Pushed in.</p><p style="line-height:2">Set wide apart.</p><p style="text-align:center">Centred.</p><p style="text-align:right">Over there.</p>
<p style="text-align:justify">Edge to edge.</p><h2>Lists</h2><ul><li>First point<ul><li>A point under it</li></ul></li><li>Second point</li></ul>
<p>Between.</p><ol><li>Step one</li><li>Step two</li></ol><p>And again.</p><ol><li>Another first step</li></ol><hr>
<table><tr><td>boat</td><td><b>back</b></td></tr><tr><td>three</td><td>two</td></tr></table>
<p>A picture: <img id="pic" alt="a blue square" style="width:48px;height:32px"></p><div class="page-break" data-break="page" contenteditable="false"></div><p>The end.</p>"""
_SET = """async (html) => { app.doc.innerHTML = html; const c = document.createElement('canvas'); c.width = 48; c.height = 32; const x = c.getContext('2d');
  x.fillStyle = '#1f4e79'; x.fillRect(0, 0, 48, 32); const pic = document.getElementById('pic'); pic.src = c.toDataURL('image/png'); await pic.decode(); }"""
#: The document as a person would say it: each block, and in it each stretch of words with how it is set.
_SAID = """async () => { await Promise.all([...app.doc.querySelectorAll('img')].map((i) => i.decode()));
  const one = (b) => b.type === 'table' ? {type: 'table', rows: b.rows.map((row) => row.map((cell) => cell.map(one)))}
    : {type: b.type, align: b.align, indent: b.indent || 0, tall: b.lineHeight || 0, list: b.list || '', level: b.level || 0, runs: (b.runs || []).reduce((all, r) => {
      const how = r.br ? 'line end' : r.img ? `picture ${Math.round(r.width)}x${Math.round(r.height)}` : JSON.stringify([r.b, r.i, r.u, r.s, r.color, r.bg, r.v ? 0 : r.size, r.font, r.href, r.v]);
      const last = all[all.length - 1]; if (last && last[0] === how && !r.br && !r.img) last[1] += r.text; else all.push([how, r.text]); return all; }, [])
      .map(([how, text]) => [how, text.replace(/\\s+/g, ' ')])};
  return app.formats.blocks().map(one); }"""


async def _saved_and_opened(tmp_path, kind: str) -> tuple[list, bytes, list]:
    from playwright.async_api import async_playwright

    page_file = ProgramAsBuilt("Writer", parts=[Part("work area", _WORK)]).write(tmp_path / f"{kind}.html")
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.resolve().as_uri())
        await page.evaluate(_SET, _DOCUMENT)
        before = await page.evaluate(_SAID)
        made = await page.evaluate("""async (kind) => { const bytes = new Uint8Array(await app.formats.write(kind).arrayBuffer());
            let s = ""; for (const b of bytes) s += String.fromCharCode(b); return btoa(s); }""", kind)
        await page.evaluate("async ([name, url]) => { app.doc.innerHTML = ''; app.doc.innerHTML = await app.formats.read({name, dataUrl: url}); }",
                            [f"harbour.{kind}", f"data:application/octet-stream;base64,{made}"])
        after = await page.evaluate(_SAID)
        await browser.close()
    return before, base64.b64decode(made), after


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["docx", "odt", "rtf", "html"])
async def test_what_was_saved_is_what_is_opened(tmp_path, kind):
    before, _made, after = await _saved_and_opened(tmp_path, kind)
    assert [b["type"] for b in after] == [b["type"] for b in before]
    for was, is_now in zip(before, after, strict=True):
        assert is_now == was, json.dumps([was, is_now], ensure_ascii=False)


@pytest.mark.asyncio
async def test_a_reader_of_word_files_that_is_not_hers_finds_all_of_it(tmp_path):
    import docx

    _before, made, _after = await _saved_and_opened(tmp_path, "docx")
    document = docx.Document(io.BytesIO(made))
    runs = {r.text.strip(" ,."): r for p in document.paragraphs for r in p.runs}
    said = {p.text: p.paragraph_format for p in document.paragraphs}
    assert runs["heavy"].bold and runs["slanted"].italic and runs["ruled"].underline and runs["struck"].font.strike and runs["both"].bold and runs["both"].underline
    assert runs["large"].font.size.pt == 24 and runs["plain-faced"].font.name == "Arial" and str(runs["red"].font.color.rgb) == "C00000"
    assert said["Pushed in."].left_indent.pt == 36 and said["Set wide apart."].line_spacing == 2.0
    assert len(document.inline_shapes) == 1 and document.inline_shapes[0].width.pt == 36
    assert any(r.target_ref == "https://example.org/tide?a=1&b=2" for r in document.part.rels.values() if r.is_external)
    # Two lists are two lists: the second one's numbers start over.
    numbered = [p for p in document.paragraphs if p.text in {"Step one", "Another first step"}]
    assert len({p._p.pPr.numPr.numId.val for p in numbered}) == 2


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("textutil") is None, reason="textutil is the macOS writer of these files")
@pytest.mark.parametrize("kind", ["docx", "odt", "rtf"])
async def test_a_file_the_system_wrote_is_opened_as_it_was_set(tmp_path, kind):
    from playwright.async_api import async_playwright

    (tmp_path / "theirs.html").write_text("""<html><body><h1 style="font-size:24pt">Harbour log</h1><p style="text-align:center">Plain, <b>heavy</b> and <i>slanted</i>,
        <span style="color:#c00000">red</span>.</p><ul><li>First<ul><li>Under it</li></ul></li><li>Second</li></ul><ol><li>One</li><li>Two</li></ol>
        <table border="1"><tr><td>boat</td><td><b>back</b></td></tr></table><p>The end.</p></body></html>""")
    made = tmp_path / f"theirs.{kind}"
    await (await asyncio.create_subprocess_exec("textutil", "-convert", kind, "-output", str(made), str(tmp_path / "theirs.html"))).wait()
    page_file = ProgramAsBuilt("Writer", parts=[Part("work area", _WORK)]).write(tmp_path / "w.html")
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.resolve().as_uri())
        said = await page.evaluate("""async ([name, url]) => { app.doc.innerHTML = await app.formats.read({name, dataUrl: url});
            const all = app.formats.blocks(); const of = (text) => all.flatMap((b) => b.runs || []).find((r) => r.text.trim() === text) || {};
            return {bold: of('heavy').b, slant: of('slanted').i, red: of('red').color, plain: of('Plain,').b, centre: all.find((b) => (b.runs || []).some((r) => r.text.includes('Plain'))).align,
                    list: all.filter((b) => b.type === 'li').map((b) => [b.list, b.level, b.runs.map((r) => r.text).join('').trim()]),
                    table: all.filter((b) => b.type === 'table').map((b) => b.rows.map((row) => row.map((c) => c.map((p) => p.runs.map((r) => r.text).join('')).join('|').trim()))), text: app.doc.innerText}; }""",
            [made.name, "data:application/octet-stream;base64," + base64.b64encode(made.read_bytes()).decode()])
        await browser.close()
    red, green, blue = (int(said["red"][n:n + 2], 16) for n in (0, 2, 4))
    assert said["bold"] and said["slant"] and red > 0xA0 and green < 0x20 and blue < 0x20 and not said["plain"] and said["centre"] == "center", said
    # It writes no lists or tables into a .docx, only their words.
    lists = [["ul", 0, "First"], ["ul", 1, "Under it"], ["ul", 0, "Second"], ["ol", 0, "One"], ["ol", 0, "Two"]]
    assert said["list"] == ([] if kind == "docx" else lists) and all(words in said["text"] for _, _, words in lists), said
    assert said["table"] == ([] if kind == "docx" else [[["boat", "back"]]]) and all(words in said["text"] for words in ("boat", "back", "The end.")), said


@pytest.mark.asyncio
async def test_what_is_said_of_words_is_in_the_order_the_format_has_for_it(tmp_path):
    """ECMA-376's order (CT_RPr, CT_PPr); a reader may leave out what comes after its place."""
    from lxml import etree

    order = {"rPr": ["rFonts", "b", "i", "strike", "color", "sz", "highlight", "u", "shd", "vertAlign"], "pPr": ["pStyle", "numPr", "pBdr", "spacing", "ind", "jc"]}
    _before, made, _after = await _saved_and_opened(tmp_path, "docx")
    tree = etree.fromstring(zipfile.ZipFile(io.BytesIO(made)).read("word/document.xml"))
    seen = 0
    for name, places in order.items():
        for said in tree.iter("{*}" + name):
            at = [places.index(etree.QName(x).localname) for x in said]
            seen += len(at) > 1
            assert at == sorted(at), etree.tostring(said)
    assert seen > 10


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("textutil") is None, reason="textutil is the macOS reader of these files")
@pytest.mark.parametrize("kind", ["docx", "odt", "rtf"])
async def test_the_system_shows_the_words_as_they_were_set(tmp_path, kind):
    _before, made, _after = await _saved_and_opened(tmp_path, kind)
    path = tmp_path / f"harbour.{kind}"
    path.write_bytes(made)
    read = await asyncio.create_subprocess_exec("textutil", "-convert", "html", "-stdout", str(path), stdout=asyncio.subprocess.PIPE)
    shown = (await read.communicate())[0].decode("utf-8", "ignore")
    assert "<b>heavy</b>" in shown and "<i>slanted</i>" in shown, shown[:3000]
    assert "Café — “naïve” {braces} a\\b 日本 😀" in shown and "tide table" in shown and "The end." in shown
    # Lists are lists and a table is a table there: three lists at the top, one inside the first, and four cells.
    # Of a .docx it says of every list that it is a bulleted one, though its viewer draws the numbers.
    bulleted, numbered = shown.count("<ul"), shown.count("<ol")
    assert shown.count("<td") == 4 and ((bulleted, numbered) == (2, 2) or (kind == "docx" and bulleted + numbered == 4)), shown[-2500:]
    # Where a link goes is not kept by this reader in a .docx, its own files included; the reader of Word files above finds it there.
    assert kind == "docx" or "https://example.org/tide?a=1&amp;b=2" in shown
