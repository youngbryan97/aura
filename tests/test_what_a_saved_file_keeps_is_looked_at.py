"""What was made in a program is looked for again in the files it saves, and what a file lost is said by name.

Found on 23 December 2026: the word processor she built in October held 44
checks of 44, and lost pictures, highlights and indents in every file it
saved. Its checks had looked in the files for the words.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.rebuilding.checks_a_person_makes import Check
from core.rebuilding.parts_a_maker_knows import the_page_for, what_she_knows_how_to_make
from core.rebuilding.the_program_as_built import Part, ProgramAsBuilt
from core.rebuilding.what_a_program_does import Feature, Genome
from core.rebuilding.what_saving_keeps import Kept, how_it_saves_and_opens, what_saving_keeps
from core.rebuilding.what_the_frame_gives import what_the_frame_gives

_PICTURE = "a picture from a file appears in the document"
_PAPER = "the paper picked is the page's"
_HIGHLIGHT = "the selected words are highlighted in the colour picked"


def _writer(folder: Path) -> tuple[Path, list[Check]]:
    """A small word processor made of what she knows, and the checks of all its parts."""
    genome = Genome(name="Writer", what_it_is="A word processor", work="A white Letter page you write on.", features=[
        Feature(name=name) for name in ("Text colour and highlight", "Insert an image", "Page setup", "Word count", "Save as")])
    knows = what_she_knows_how_to_make(genome)
    features, frame = what_the_frame_gives([Feature(name="Open", how="open a document file"), Feature(name="Save", how="save the document")], [], "",
                                           saving_as=True, usual="docx")
    program, checks = ProgramAsBuilt("Writer").with_part(the_page_for(genome)), []
    for part, own in [*knows.given.values(), *((frame[f.name].part, frame[f.name].checks) for f in features)]:
        program = program.with_part(Part(part.name, part.code, part.serves))
        checks += own
    return program.write(folder / "writer.html"), checks


@pytest.mark.slow
def test_a_file_that_loses_something_is_said_to_and_one_that_does_not_is_not(tmp_path):
    page, checks = _writer(tmp_path)
    whole = asyncio.run(what_saving_keeps(page, checks))
    assert whole.its_own == ".docx" and whole.not_opened == [".pdf"]
    for kind in (".docx", ".odt", ".rtf", ".html"):
        assert whole.lost[kind] == [] and {_PICTURE, _PAPER, _HIGHLIGHT} <= set(whole.comes_back[kind]), (kind, whole)
    # Plain text keeps no colour and no picture, and that is said too.
    assert {_PICTURE, _HIGHLIGHT} <= set(whole.lost[".txt"])
    # A count of words shown in a dialog is not in the document, so no file is blamed for it.
    assert not any("count" in what.lower() for what in [*whole.comes_back[".docx"], *whole.lost[".docx"]])

    text = page.read_text("utf-8")
    assert text.count("documentElement().innerHTML = html;") == 1
    page.write_text(text.replace("documentElement().innerHTML = html;", 'documentElement().innerHTML = html.replace(/<img[^>]*>/g, "");'), "utf-8")
    faulty = asyncio.run(what_saving_keeps(page, checks))
    assert faulty.lost[".docx"] == [_PICTURE] and _HIGHLIGHT in faulty.comes_back[".docx"]
    assert _PICTURE in faulty.said() and _HIGHLIGHT not in faulty.said()


@pytest.mark.unit
def test_how_it_saves_and_opens_is_read_from_the_checks_that_did_it():
    saves = Check.model_validate({"feature": "Export", "steps": [{"do": "type", "value": "Look for me"}, {"do": "click", "target": "Export"},
        {"do": "fill", "target": "Name", "value": "Look out"}, {"do": "click", "target": "OK"}], "expect": [{"see": "download", "target": "Look for me", "value": ".xyz"}]})
    opens = Check.model_validate({"feature": "Bring in", "steps": [{"do": "type", "value": "Before"}, {"do": "click", "target": "Bring in"},
        {"do": "give_file", "target": "a.xyz", "value": "In the file"}], "expect": [{"see": "text", "target": "In the file"}]})
    ways, opening = how_it_saves_and_opens([saves, opens])
    assert [[(s.do, s.target) for s in way] for way in ways] == [[("click", "Export"), ("fill", "Name"), ("click", "OK")]]
    assert [(s.do, s.target) for s in opening] == [("click", "Bring in")]


@pytest.mark.unit
def test_a_program_that_saves_nothing_or_opens_nothing_has_nothing_said_of_its_files(tmp_path):
    bold = Check.model_validate({"feature": "Bold", "steps": [{"do": "click", "target": "Bold"}], "expect": [{"see": "style", "target": "x", "property": "font-weight", "value": "bold"}]})
    kept = asyncio.run(what_saving_keeps(tmp_path / "never_opened.html", [bold]))
    assert kept == Kept() and kept.said() == ""


@pytest.mark.unit
def test_what_is_said_names_what_the_programs_own_kind_lost_and_counts_the_rest():
    said = Kept(comes_back={".odt": ["bold", "a picture"], ".docx": ["bold"], ".txt": []},
                lost={".odt": [], ".docx": ["a picture"], ".txt": ["bold", "a picture"]}, its_own=".docx").said()
    assert "as .docx" in said and "1 of 2 things came back" in said and "a picture" in said and ".odt 2" in said and ".txt 0" in said
