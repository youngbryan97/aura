"""What she makes, she asks her library, the web and her own model about first, as advisers (core/making/consulting.py)."""
from __future__ import annotations

import asyncio

from core.making.consulting import Consulted, Said, consult, questions_of
from core.making.inquiry import Question


def _her_model():
    written = []

    async def write(prompt, _room):
        written.append(prompt)
        return "Make the clash plain at a glance, and let a shopping list be ticked off."

    return write, written


QUESTIONS = [Question("how to build it", q, s, ("web", "library")) for q, s in [("Which foods cause the most allergies?", "common food allergens"),
                                                                                ("How is a recipe scaled?", "scaling recipe servings")]]


def test_covered_questions_do_not_consult_the_model():
    """Bryan, 27 November 2026: the internet, her own models and her Wikipedia corpus, for advice, as consulting."""
    write, written = _her_model()
    looked = []

    def library(query):
        looked.append(query)
        return [("Food allergy", "wikipedia", "The most common are milk, eggs, peanuts, tree nuts, fish, shellfish, wheat and soy.")] if "allergens" in query else []

    async def web(queries):
        return [(queries[1], "https://example.org/scale", "Scaling recipes", "Multiply each amount by the servings wanted over the servings it makes.")]

    got = asyncio.run(consult(QUESTIONS, write=write, library=library, web=web, advice_on="a dinner planner"))
    # Looked up by the words to look it up by, and by the question as it is asked.
    assert looked == ["common food allergens", "Which foods cause the most allergies?", "scaling recipe servings", "How is a recipe scaled?"]
    assert [s.source for s in got.said] == ["web", "library"]
    reading = got.reading()
    assert "advice to weigh and not what is so" in reading
    assert "- library, Food allergy (wikipedia): The most common are milk" in reading
    assert "- web, Scaling recipes <https://example.org/scale>: Multiply each amount" in reading
    assert not written


def test_the_model_is_consulted_after_both_sources_for_one_unresolved_question():
    seen = set()
    question = Question("how to build it", "How do list items get checked off?", "checklist", ("web", "library", "her model"))

    def library(_query):
        seen.add("library")
        return []

    async def web(_queries):
        await asyncio.sleep(0)
        seen.add("web")
        return []

    async def write(prompt, _room):
        assert seen == {"web", "library"}
        assert question.asked in prompt
        return "Test whether a checked item remains checked after reloading."

    got = asyncio.run(consult([question], write=write, library=library, web=web))
    assert [item.source for item in got.said] == ["her model"]
    assert got.said[0].question == question.asked


def test_a_source_that_does_not_answer_holds_nothing_up(monkeypatch):
    from core.making import consulting

    monkeypatch.setattr(consulting, "WEB_S", 0.05)
    write, _written = _her_model()

    def library(_query):
        raise OSError("the library is not on this machine")

    async def web(_queries):
        await asyncio.sleep(5)

    got = asyncio.run(consult(QUESTIONS, write=write, library=library, web=web))
    assert got.said == [] and got.reading() == "" and got.asked == [q.asked for q in QUESTIONS]


def test_nothing_is_looked_up_where_there_is_nothing_to_ask():
    write, written = _her_model()
    got = asyncio.run(consult([], write=write, library=lambda q: 1 / 0, web=None))
    assert got.asked == [] and got.said == [] and written == []


def test_what_is_asked_is_built_from_what_there_is_and_not_written_by_her_model():
    """Bryan, 30 November 2026: the system works out what to look up; "The model will hallucinate"."""
    asked = questions_of(["The list is sorted by name", "Bea should come before Cy", "The list is sorted by name"],
                         helped=["How is a list of names sorted?"], written_in="JavaScript")
    assert [(q.asked, q.search) for q in asked] == [
        ("The list is sorted by name", "The list is sorted by name JavaScript"),
        ("Bea should come before Cy", "Bea should come before Cy JavaScript"),
        ("How is a list of names sorted?", "How is a list of names sorted JavaScript")]


def test_what_is_read_is_kept_short_and_each_answer_says_where_it_came_from():
    long = "word " * 400
    reading = Consulted(["Q?"], [Said("Q?", "library", "Title (shelf)", consulting_short(long))]).reading()
    assert reading.count("word") < 100 and "library, Title (shelf)" in reading


def consulting_short(text):
    from core.making.consulting import _short

    return _short(text)


def test_her_design_is_written_with_what_her_sources_say(tmp_path, monkeypatch):
    """The design is asked for with the reading in it, and the work shows what was consulted."""
    # Her encoder, which another test can have loaded, would read how near this made-up passage is to the question.
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda _texts: [])
    from core.making import maker
    from core.making.design import Asked
    from core.understanding.workbench import Work

    prompts = []

    looked = []

    async def ask(prompt, shape, _room):
        prompts.append((shape.__name__, prompt))
        if shape is Asked:
            return Asked(asks=["an app"])
        return None

    async def write(prompt, _room):
        return "Show each clash beside the dish."

    work = Work("w", "dinner")
    made = maker._Maker("Make me an app for my dinner party", ask=ask, write=write, work=work, folder=tmp_path, browser=None)

    async def library_and_web(asked, **how):
        return await consult(asked, library=lambda q: looked.append(q) or [("Food allergy", "wikipedia", "Peanuts and shellfish are common.")],
                             web=_nothing_found, **how)

    import core.making.consulting as consulting_module

    original = consulting_module.consult
    consulting_module.consult = library_and_web
    try:
        asyncio.run(made.designed())
    finally:
        consulting_module.consult = original
    designed = [p for name, p in prompts if name == "Design"]
    assert designed and "Peanuts and shellfish are common." in designed[0] and "Show each clash beside the dish." not in designed[0]
    assert looked and "dinner party" in looked[0] and looked[0] != "Make me an app for my dinner party" \
        and not any("Engineered pieces" in q or "Tools can be written in" in q for q in looked), \
        "her sources are asked about what was asked for, broken into what it is about, and not about what she makes things from"
    assert not any(name == "ToAsk" for name, _p in prompts), "her model writes nothing of what is looked up"
    assert any(h.get("what") == "consulted" for h in work._happened) and made.consulted is not None


async def _nothing_found(_queries):
    return []


def test_a_mend_that_gained_nothing_is_written_again_with_what_her_sources_say_of_what_still_fails(tmp_path, monkeypatch):
    import core.making.consulting as consulting_module
    from core.making import maker
    from core.making.trying import Result, Trial
    from core.understanding.workbench import Work

    from tests.test_making_programs import _design

    consulted, written = [], []

    async def consulting(asked, **how):
        consulted.append(asked)
        return Consulted(["How is a list sorted by name?"], [Said("How is a list sorted by name?", "library", "Sorting (wikipedia)", "Compare the names with localeCompare.")])

    async def write(prompt, _room, **_how):
        written.append(prompt)
        return "nothing to change"

    monkeypatch.setattr(consulting_module, "consult", consulting)
    made = maker._Maker("a list", ask=None, write=write, work=Work("w", "a list"), folder=tmp_path, browser=None)
    made.design, made.parts = _design(), maker.Parts(functions={"initial": "initial() { return {}; }"})
    made.trial = Trial()
    failing = [Result("The list is sorted by name", False, "Bea should come before Cy")]
    from core.language.english_grammar import prewarm_english_grammar

    prewarm_english_grammar()  # as her boot warms it, so no turn pays for the load
    for warm in (0.2, 0.5, 0.8):
        asyncio.run(made._a_mend(failing, warm=warm))
    # Asked as how the rule is built, read by its grammar, and not the rule and its failure pasted in.
    assert len(consulted) == 1 and consulted[0][0].asked == "how to sort a list by name in a JavaScript game", [q.asked for q in consulted[0]]
    assert "Compare the names with localeCompare." not in written[0]
    assert all("Compare the names with localeCompare." in w for w in written[1:])
    steps = [row["title"] for row in made.work.seen()["happened"] if row["what"] == "step"]
    assert steps[steps.index("Asking her library, the web and her own model about: The list is sorted by name") + 1] == \
        "Mending it, with what her sources said: The list is sorted by name", "what she does after asking is the mend, and it says so"


def test_what_her_library_gives_that_does_not_answer_the_question_is_left_on_the_shelf():
    """LIVE 28 November 2026, asked how a reading tracker should keep its data, her library gave Ember.js, Google Cloud Datastore
    and Object REXX: its search finds any page that shares a word."""
    from core.making import consulting
    from core.memory.embedding_model import query_prompt

    asked = query_prompt("document")
    questions = {asked + q for q, _p in consulting.ANSWERS} | {asked + "How should a reading tracker keep its books between uses?"}
    passages = {p: [0.6, 0.8] for _q, p in consulting.ANSWERS}
    passages.update({"Local storage keeps a page's data in the browser after it is closed.": [0.9, 0.436],
                     "Ember.js is a JavaScript framework for building web applications.": [0.2, 0.98]})

    def vectors(texts):
        return [[1.0, 0.0] if text in questions else passages[text] for text in texts]

    said = list(passages)[-2:]
    assert consulting.answering("How should a reading tracker keep its books between uses?", said, vectors) == [True, False]
    assert consulting.answering("How should a reading tracker keep its books between uses?", said, lambda _texts: []) == [True, True], \
        "where her encoder is not there, every passage is read as it was"


def test_independent_references_can_run_in_parallel(monkeypatch):
    import threading

    from core.making import consulting

    monkeypatch.setattr(consulting, "WEB_S", 2.0)
    web_started, library_started = threading.Event(), threading.Event()
    write, written = _her_model()

    def library(query):
        library_started.set()
        assert web_started.wait(1.0)
        return [("Recipe scaling", "wikipedia", "Use the ratio of desired to original servings.")] if "scaling" in query else []

    async def web(queries):
        web_started.set()
        assert await asyncio.to_thread(library_started.wait, 1.0)
        return [(queries[0], "https://example.org/a", "Allergens", "Milk, eggs and peanuts are the most common.")]

    got = asyncio.run(consult(QUESTIONS, write=write, library=library, web=web, advice_on="a dinner planner"))
    assert [item.source for item in got.said] == ["web", "library"]
    assert not written

def test_the_questions_that_helped_before_are_asked_again_of_failures_like_it():
    """Bryan, 29 November 2026: better questions about how to fix, what to fix and why something fails. The questions whose
    answers went into kept mends of failures like this are looked up again, by the record and not by her model's choice."""
    write, _written = _her_model()
    looked = []
    asked = questions_of(["A dinner planner's clash is not shown."], helped=["How do calendar apps show two events at the same time?"])
    asyncio.run(consult(asked, write=write, library=lambda q: looked.append(q) or [], web=lambda q: _no_web(q)))
    assert "How do calendar apps show two events at the same time" in looked


async def _no_web(_queries):
    return []


def test_her_library_is_searched_widely_by_words_and_what_answers_nearest_by_meaning_is_kept():
    """Bryan, 29 November 2026: better searches on her Wikipedia corpus. Retrieve by words, rerank by meaning."""
    from core.making import consulting

    def vectors(texts):
        words = sorted({w for t in texts for w in str(t).lower().replace("?", " ").replace(".", " ").split()})
        return [[float(w in str(t).lower().replace("?", " ").replace(".", " ").split()) for w in words] for t in texts]

    consulting._BOUND.clear()
    try:
        question = "How does a spaced repetition schedule decide when a word is reviewed again?"
        passages = ["The Bear is an American comedy-drama television series.",
                    "Spaced repetition decides when a word is reviewed again: each review is put off longer the better it is known.",
                    "A schedule is a plan of when things happen.",
                    "Spaced repetition is a learning technique; each word is reviewed again when it is due, by a schedule."]
        got = consulting.nearest_answers(question, passages, 2, vectors=vectors)
        assert got and set(got) <= {1, 3} and len(got) <= 2
        # Without her encoder, what was found first, as many as are kept.
        assert consulting.nearest_answers(question, passages, 2, vectors=lambda texts: []) == [0, 1]
    finally:
        consulting._BOUND.clear()
