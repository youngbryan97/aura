"""What is quoted from the pages read is what is near the question and borne out by other pages (what_pages_agree_on.py)."""
from __future__ import annotations

import re

from core.search.research_pipeline import ResearchSearchPipeline
from core.search.what_pages_agree_on import borne_out

ASKED = "who built the harbour at Ostrel"


def words(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 2 and word not in {"the", "who", "was"}]


def said(*pages):
    return [(f"page{number}", sentence) for number, page in enumerate(pages) for sentence in page]


def test_what_two_pages_say_comes_before_what_one_says():
    sentences = said(["The harbour at Ostrel was built by Maren Dahl.", "The harbour at Ostrel has a small cafe nowadays."],
                     ["Maren Dahl built the great harbour when Ostrel was poor."], ["Ostrel harbour is cold in winter and quiet."])
    best = [sentences[place][1] for place in borne_out(ASKED, sentences, words)[:2]]
    assert all("Maren Dahl" in one for one in best)


def test_a_page_that_repeats_itself_has_one_vote():
    again = [f"The harbour at Ostrel was built by giants, {way}." for way in ("they say", "we hear", "it is told")]
    sentences = said(again, ["The harbour at Ostrel was built by Maren Dahl."], ["Maren Dahl built the harbour at Ostrel."])
    assert "Maren Dahl" in sentences[borne_out(ASKED, sentences, words)[0]][1]


def test_a_word_that_is_everywhere_decides_little():
    sentences = said(["Ostrel is a town.", "Ostrel has a church.", "Ostrel lies north.", "It was built in stone by hand, the harbour."])
    assert "built" in sentences[borne_out(ASKED, sentences, words)[0]][1]


def test_the_page_that_is_the_one_asked_for_is_heard_first():
    sentences = said(["A harbour was built at Ostrel, and it is broad."], ["The harbour at Ostrel was begun in a storm."])
    assert [sentences[borne_out(ASKED, sentences, words, standing)[0]][0] for standing in ({"page0": 0.2, "page1": 1.6}, {"page0": 1.6, "page1": 0.2})
            ] == ["page1", "page0"]


def test_what_holds_no_word_of_the_question_is_left_out():
    sentences = said(["Nothing here is of any use.", "The harbour was built long ago."])
    assert borne_out(ASKED, sentences, words) == [1]
    assert borne_out(ASKED, [], words) == []


def test_her_search_says_it(tmp_path):
    pipe = ResearchSearchPipeline()
    read = [{"url": "https://a.example", "text": "Who built the harbour at Ostrel? Read on to find out more about it. The harbour at Ostrel was built by Maren Dahl."},
            {"url": "https://b.example", "text": "Maren Dahl built the harbour when Ostrel was still poor. Boats are for hire in the summer months."}]
    answer, facts = pipe._deterministic_synthesis(ASKED, read)
    assert "Maren Dahl" in answer and "Boats" not in answer and facts
    # Where no sentence holds a word of the question, the pages' own opening is given.
    answer, facts = pipe._deterministic_synthesis("zebra", read)
    assert answer.startswith("Who built the harbour") and facts
