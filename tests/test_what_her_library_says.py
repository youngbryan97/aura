"""What her library says to a question is words of an article, with how sure she is, and her model has no part in it."""
from __future__ import annotations

from pathlib import Path

import pytest

import core.knowledge.what_her_library_says as library
from core.knowledge.local_corpus import LocalCorpusStore
from core.knowledge.passage_index import PassageIndex, build
from core.language.pointing_at_words import Pointed

ARTICLES = [
    ("HMS Endeavour",
     "HMS Endeavour was a Royal Navy research vessel of the eighteenth century.\n\n"
     "Her commander on the first voyage of discovery to the Pacific was James Cook, who charted New Zealand.", "wikipedia"),
    ("James Cook",
     "James Cook was a British explorer, navigator, cartographer and naval officer.\n\n"
     "File:Captain James Cook portrait by Nathaniel Dance, who painted him in London.jpg\n\n"
     "He was born in Marton in Yorkshire in 1728 and joined the merchant navy as a teenager. He died in Hawaii in 1779.", "wikipedia"),
    ("Marton", "Marton is a village in the borough of Middlesbrough in North Yorkshire, England.", "wikipedia"),
]


@pytest.fixture(autouse=True)
def every_sentence_answers(monkeypatch):
    """The reader that says whether a sentence answers, saying of each that it does."""
    monkeypatch.setattr(library, "how_well_each_answers", lambda question, sentences: [6.0] * len(sentences))


def _at(text: str, words: str, worth: float) -> Pointed:
    """A reader that points at ``words`` of ``text`` and finds them ``worth`` better than silence."""
    start = text.index(words)
    return Pointed(((start, start + len(words)),), (worth,), (0.0,), 0.0)


@pytest.fixture
def hers(tmp_path: Path):
    corpus = tmp_path / "corpus.db"
    store = LocalCorpusStore(corpus)
    store.add_documents(ARTICLES)
    build(corpus, tmp_path / "paragraphs", threads=1, heap_bytes=50_000_000)
    return store, PassageIndex(tmp_path / "paragraphs", corpus)


def test_a_paragraph_that_only_says_he_is_gathered_from_his_article(hers):
    store, index = hers
    found = library.gathered("Where did James Cook, who charted New Zealand, die?", store=store, index=index, limit=5)
    assert any("He died in Hawaii" in paragraph for title, paragraph in found if title == "James Cook")
    assert not any("File:" in paragraph for _title, paragraph in found)


def test_the_answer_is_words_of_the_article_with_the_sentence_they_stand_in():
    places = [("James Cook", ARTICLES[1][1].split("\n\n")[2]), ("Marton", ARTICLES[2][1])]
    read = [_at(f"James Cook: {places[0][1]}", "1779", 20.0), _at(f"Marton: {places[1][1]}", "Middlesbrough", 2.0)]
    first, second = library.answers_among("In what year did James Cook die?", places, read)
    assert (first.words, first.title, first.sentence) == ("1779", "James Cook", "He died in Hawaii in 1779.")
    assert first.sure > second.sure


@pytest.mark.parametrize(("passage", "answer"), [
    ("He was president of the St. Louis Chapter of the American Institute of Architects from 1893 to 1895.", "1893 to 1895"),
    ("He designed schools. Harry Belafonte Jr. was born on March 1, 1927, at Lying-in Hospital in Harlem.", "March 1, 1927"),
    ("Voters in the U.S. approved a $98.4 million bond in 2000. It paid for a new school.", "$98.4 million"),
])
def test_a_sentence_is_not_cut_at_a_full_stop_that_ends_no_sentence(passage, answer):
    first = library.answers_among("What was it?", [("A title", passage)], [_at(f"A title: {passage}", answer, 20.0)])[0]
    assert first.words == answer and first.sentence in passage
    assert first.sentence.startswith(("He was president", "Harry Belafonte", "Voters in")) and first.sentence.endswith(("1895.", "Harlem.", "2000."))


def test_an_answer_that_runs_over_such_a_full_stop_is_still_an_answer():
    passage = "The prize was worth 400 U.S. dollars that year. It was not given again."
    first = library.answers_among("How much was the prize?", [("Prize", passage)], [_at(f"Prize: {passage}", "400 U.S. dollars", 20.0)])[0]
    assert (first.words, first.sentence) == ("400 U.S. dollars", "The prize was worth 400 U.S. dollars that year.")


def test_without_a_parser_a_sentence_is_cut_at_its_full_stops(monkeypatch):
    monkeypatch.setattr("core.language.english_grammar.parse", lambda text, name=None: None)
    assert library._whole("It was small. He died in 1779. It rained.", "He died in 1779.") == "He died in 1779."


def test_words_the_question_says_itself_are_no_answer():
    places = [("San Martín Palace", "The San Martín Palace is in Buenos Aires.")]
    read = [_at("San Martín Palace: " + places[0][1], "San Martín Palace", 25.0)]
    assert library.answers_among("Who designed the San Martín Palace?", places, read) == ()


def test_the_same_answer_in_two_places_is_one_answer():
    places = [("James Cook", "He died on 14 February 1779."), ("Hawaii", "James Cook was killed there in 1779."), ("Marton", "It had 300 people in 1801.")]
    read = [_at("James Cook: " + places[0][1], "14 February 1779", 18.0), _at("Hawaii: " + places[1][1], "1779", 15.0),
            _at("Marton: " + places[2][1], "1801", 3.0)]
    assert [one.words for one in library.answers_among("When did James Cook die?", places, read)][1:] == ["1801"]


def test_a_place_that_speaks_of_what_was_asked_is_believed_before_one_that_does_not():
    places = [("Kinoko Nasu", "Clock Tower 2015 was written in 2014."), ("Teikoku", "In 2014 Teikoku released the album Fake World Wonderland.")]
    read = [_at("Kinoko Nasu: " + places[0][1], "Clock Tower 2015", 16.0), _at("Teikoku: " + places[1][1], "Fake World Wonderland", 15.0)]
    assert library.answers_among("What album did Teikoku release in 2014?", places, read)[0].words == "Fake World Wonderland"


def test_without_a_reader_nothing_is_said_and_nothing_is_kept(monkeypatch):
    monkeypatch.setattr(library, "gathered", lambda question, **_: [("Marton", ARTICLES[2][1])])
    monkeypatch.setattr(library, "point_in_each", lambda texts, question: None)
    assert library.what_it_says("Where is Marton?") == ()
    assert "Where is Marton?" not in library._KEPT


def test_a_question_asked_twice_is_read_once(monkeypatch):
    reads = []
    monkeypatch.setattr(library, "_KEPT", {})
    monkeypatch.setattr(library, "gathered", lambda question, **_: [("Marton", ARTICLES[2][1])])
    monkeypatch.setattr(library, "point_in_each", lambda texts, question: reads.append(question) or [_at(texts[0], "Middlesbrough", 20.0)])
    assert library.what_it_says("In which borough is  Marton?") == library.what_it_says("In which borough is Marton?")
    assert reads == ["In which borough is Marton?"]
    assert library.already_read("In which borough is Marton?")[0].words == "Middlesbrough"
    assert library.already_read("Who lives in Marton?") == ()


def _sureness(question: str, *said: tuple[str, str, str]) -> list[float]:
    """How sure she is of each (title, paragraph, words pointed at), all pointed at alike."""
    places = [(title, paragraph) for title, paragraph, _words in said]
    return [one.sure for one in library.answers_among(question, places, [_at(f"{t}: {p}", words, 18.0) for t, p, words in said])]


def test_several_answers_that_look_as_good_leave_her_unsure_of_each():
    names = ("Liaquat Ali Khan", "Nawaz Sharif", "Yahya Khan")
    said = [("Pakistan", f"Later {name} was the PM of Pakistan for some years.", name) for name in names]
    (alone,), together = _sureness("who is PM of Pakistan", said[0]), _sureness("who is PM of Pakistan", *said)
    assert max(together) < alone and max(together) < 0.5 and sum(together) < 1.0


def test_an_answer_two_articles_give_is_surer_than_one_only_one_gives():
    asked, one = "What is the capital of Croatia?", ("Croatia", "Its capital is Zagreb.", "Zagreb")
    assert _sureness(asked, one, ("Sava", "It flows through Zagreb, the capital of Croatia.", "Zagreb"))[0] > _sureness(asked, one)[0]


@pytest.mark.parametrize(("left", "right"), [
    ("7", "7 million"),
    ("-7", "+7"),
    ("12 mW", "12 MW"),
    ("North transit terminal", "Transit terminal North"),
])
def test_distinct_values_do_not_boost_each_other(left, right):
    question = "What value does the field survey give for the terminal?"
    first = ("Field survey", f"The field survey gives {left} for the terminal.", left)
    second = ("Terminal review", f"The review says the field survey gives {right} for the terminal.", right)
    assert len(_sureness(question, first, second)) == 2


def test_a_copied_sentence_does_not_supply_corroboration():
    question = "What district has the terminal?"
    sentence = "The district that has the terminal is Northborough."
    one = ("Terminal", sentence, "Northborough")
    copy = ("Transit atlas", sentence, "Northborough")
    assert _sureness(question, one, copy) == _sureness(question, one)


def test_a_year_does_not_corroborate_the_day_of_an_event():
    question = "When did the terminal open?"
    date = ("Terminal", "The terminal opened on 16 March 1972.", "16 March 1972")
    year = ("Transit", "The terminal opened in 1972.", "1972")
    places = [(title, paragraph) for title, paragraph, _ in (date, year)]
    read = [_at(f"{t}: {p}", words, 18.0) for t, p, words in (date, year)]
    pointed = library._pointed_at(question, places, read)
    precise = next(one for one in pointed if one.words == "16 March 1972")
    assert library._weight(question, precise, places, 6.0, pointed) == library._weight(
        question, precise, places, 6.0, [precise],
    )
    assert len(_sureness(question, date, year)) == 1


def test_an_answer_in_a_title_needs_a_passage_that_actually_contains_it():
    places = [("Northborough", "A station opened there.")]
    read = [_at("Northborough: A station opened there.", "Northborough", 20.0)]
    assert library.answers_among("What district has the station?", places, read) == ()


def test_an_answer_in_a_title_is_taken_where_the_passage_names_it():
    """22 December 2026: she was asked who was awarded the 2020 Euler Medal, had the article, and said her library did not say."""
    title, paragraph = "Marston Conder", "Conder is a mathematician. In 2021 it was announced that Conder had been awarded the 2020 Euler Medal."
    said = library.answers_among("Who was awarded the 2020 Euler Medal?", [(title, paragraph)], [_at(f"{title}: {paragraph}", title, 20.0)])
    assert [(one.words, one.sentence) for one in said] == [(title, "In 2021 it was announced that Conder had been awarded the 2020 Euler Medal.")]


def test_speaking_of_all_of_a_question_says_more_where_the_question_says_more():
    short = _sureness("When did Tesla start?", ("Giga New York", "Tesla said it would start in 2017.", "2017"))
    long = _sureness("When did Tesla start building solar roofs in Buffalo with Panasonic?",
                     ("Giga New York", "Tesla will start building solar roofs in Buffalo with Panasonic in 2017.", "2017"))
    assert long[0] > short[0]


def test_a_sentence_that_does_not_answer_makes_her_less_sure(monkeypatch):
    said = ("Tesla Energy", "The Solar Roof was to be made at a factory, which opened in late August 2017.", "2017")
    before = _sureness("In what year did Tesla start?", said)
    monkeypatch.setattr(library, "how_well_each_answers", lambda question, sentences: [-6.0] * len(sentences))
    assert _sureness("In what year did Tesla start?", said)[0] < before[0] / 2


def test_where_nothing_can_tell_whether_a_sentence_answers_nothing_is_said(monkeypatch):
    monkeypatch.setattr(library, "_KEPT", {})
    monkeypatch.setattr(library, "how_well_each_answers", lambda question, sentences: None)
    monkeypatch.setattr(library, "gathered", lambda question, **_: [("Marton", ARTICLES[2][1])])
    monkeypatch.setattr(library, "point_in_each", lambda texts, question: [_at(texts[0], "Middlesbrough", 20.0)])
    assert library.what_it_says("In which borough is Marton?") == () and library._KEPT == {}
