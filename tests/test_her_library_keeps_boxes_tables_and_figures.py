"""A page of Wikipedia keeps its fact box, its tables and the words its templates show when it becomes a page of her library."""
from __future__ import annotations

import pytest

from tools.knowledge_substrate.wikitext import text_of


def test_the_prose_is_kept_and_the_markup_is_not():
    text = text_of(
        "{{Infobox planet|name=Mars}}\n'''Mars''' is the [[Solar System|fourth planet]] from the [[Sun]].<ref>NASA fact sheet</ref>\n"
        "== Exploration ==\nRovers include [https://nasa.gov Curiosity] and Perseverance.<!-- a note to editors -->\n[[File:Mars.jpg|thumb|A [[Mars]] photo]]"
    )
    assert text.startswith("Mars is the fourth planet from the Sun.")
    assert "Exploration.\nRovers include Curiosity and Perseverance." in text
    assert not any(mark in text for mark in ("{{", "[[", "<ref", "NASA fact", "note to editors", "photo", "''"))


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ("The hull is {{convert|110|m|ft|abbr=on}} long and {{convert|12.5|m}} wide.", "The hull is 110 m long and 12.5 m wide."),
        ("A walk of {{convert|5|to|7|km|mi}}.", "A walk of 5 to 7 km."),
        ("She is {{convert|5|ft|9|in|cm}} tall.", "She is 5 ft 9 in tall."),
        ("where {{mvar|m}} is the mass and {{math|''v''}} is the speed", "where m is the mass and v is the speed"),
        ("so {{math|''E'' {{=}} ''mc''<sup>2</sup>}} holds", "so E = mc^2 holds"),
        ("born {{birth date and age|1952|03|28|df=y}} in Lyon", "born 28 March 1952 in Lyon"),
        ("opened in {{start date|1931|5}}", "opened in May 1931"),
        ("the word {{lang|fr|mairie}} means town hall", "the word mairie means town hall"),
        ("[[HMS Kite|{{HMS|Kite}}]] sailed {{circa|1790}}", "HMS Kite sailed c. 1790"),
        ("the salt [[Example salt|K[PtCl3(C2H4)]]] is yellow", "the salt K[PtCl3(C2H4)] is yellow"),
        ("three [[Example gun|{{convert|3|in|adj=on}} guns]]", "three 3 in guns"),
        ("Mara Lind ({{IPA|en|m}}; born 4 May 1970) sings.{{citation needed|date=May 2020}}", "Mara Lind (born 4 May 1970) sings."),
        ("the set {{math|{0, 1} }} is small", "the set {0, 1} is small"),
        ("{{nihongo|Tea ceremony|茶道|sadō}} is old", "Tea ceremony (茶道, sadō) is old"),
        ("aged {{ayd|1954|3|8|2025|11|24}}", "aged 71 years, 261 days"),
        ("the 19<sup>th</sup> day &ndash; 5&nbsp;km", "the 19th day – 5 km"),
    ],
)
def test_a_template_in_a_sentence_becomes_the_words_it_shows(written, read):
    assert text_of(written) == read


def test_a_formula_is_kept_whole():
    assert text_of(r"It is <math>\frac{{a}}{b}</math> here.") == r"It is \frac{{a}}{b} here."


def test_a_fact_box_stands_after_the_opening():
    text = text_of(
        "{{Infobox person\n| name = Mara Lind\n| image = Mara.jpg\n| image_size = 200px\n| birth_date = {{birth date|1970|5|4}}\n| birth_place = [[Bergen]], Norway\n"
        "| occupation = {{hlist|Singer|Painter}}\n| death_date =\n| spouse = {{plainlist|\n* A. Berg\n* C. Dahl\n}}\n}}\n'''Mara Lind''' is a singer.\n\n== Life ==\nShe was born by the sea."
    )
    opening, _, life = text.partition("\nLife.\n")
    assert opening.split("\n")[0] == "Mara Lind is a singer."
    assert "birth date: 4 May 1970; birth place: Bergen, Norway; occupation: Singer, Painter; spouse: A. Berg, C. Dahl" in opening
    assert "Mara.jpg" not in text and "200px" not in text and "death date" not in text
    assert life == "She was born by the sea."


def test_each_row_of_a_table_says_what_its_cells_are():
    text = text_of(
        "== Awards ==\n{| class=\"wikitable\"\n|-\n! Year !! Prize !! Work !! Result\n|-\n| rowspan=\"2\" | 1999 || Silver Lamp || ''Tide'' || {{won}}\n|-\n| Golden Oar\n| ''Shore''\n| {{nom}}\n|}\nThat is all."
    )
    assert "Awards: Year: 1999; Prize: Silver Lamp; Work: Tide; Result: Won" in text
    assert "Awards: Year: 1999; Prize: Golden Oar; Work: Shore; Result: Nominated" in text
    assert "wikitable" not in text and text.endswith("That is all.")


def test_a_cell_that_begins_with_a_sign_stays_a_cell():
    text = text_of("{|\n! Time\n! Wind\n! Runner\n|-\n| 14.4\n|{{wind|-0.6}}\n| Lind\n|-\n| 14.5\n|{{wind|+1.2}}\n| Berg\n|}")
    assert text.split("\n") == ["Time: 14.4; Wind: -0.6; Runner: Lind", "Time: 14.5; Wind: +1.2; Runner: Berg"]


def test_a_table_within_a_table_and_a_caption():
    text = text_of("{|\n|+ Crew\n! Name !! Post\n|-\n| Lind || Mate\n|-\n| colspan=2 | Later\n|-\n| Berg || {{unbulleted list|Cook|Mate}}\n|}")
    assert text.split("\n") == ["Crew: Name: Lind; Post: Mate", "Crew: Later", "Crew: Name: Berg; Post: Cook, Mate"]


def test_a_line_that_begins_with_the_code_for_a_pipe_is_no_row():
    text = text_of("== Crew ==\n{{!}} Lind sailed first.\n{|\n! Name !! Post\n|-\n| Berg || {{!}} Cook\n|}\nThat is all.")
    assert [line for line in text.split("\n") if line] == ["Crew.", "| Lind sailed first.", "Crew: Name: Berg; Post: Cook", "That is all."]
    assert text_of("One {{!}} two") == "One | two"


def test_a_box_whose_first_fact_is_empty_keeps_the_others():
    text = text_of("{{Infobox enzyme\n| name = ; \n| image = \n| mass = 40 kDa\n| found in = kelp\n}}\nIt cuts sugar.")
    assert "mass: 40 kDa" in text and "found in: kelp" in text


def test_an_article_that_cannot_be_read_does_not_end_the_build(monkeypatch, caplog):
    from tools.knowledge_substrate import ingest_wikipedia

    def read(raw):
        raise ValueError("no")

    monkeypatch.setattr(ingest_wikipedia, "text_of", read)
    assert ingest_wikipedia._body("Kelp", "It grows.") == ""
    assert "'Kelp' could not be read" in caplog.text


def test_broken_markup_neither_hangs_nor_raises():
    for raw in ("{{" * 500, "[[a|" * 500 + "]]" * 3, "{|\n|-\n" * 50, "{{a|b=[[c|d}} e]]", "}}" * 200 + "{{convert|", "{{convert|}} {{birth date|}} {{lang}} {{frac}} {{ayd|1|2}}"):
        assert isinstance(text_of(raw), str)
