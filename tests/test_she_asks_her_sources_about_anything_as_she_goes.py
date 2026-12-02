"""Whatever she does not understand she may ask her sources about as she goes; what they say informs, and her whole mind
decides (core/cognition/asking_her_sources.py).

Bryan, 29 November 2026: "she should be able to ping all for general understandings of things and descriptions and
rules and strategies etc. even as she's in the middle of a task"; "i think we can do better than key-word matching";
"her model and web search dont decide ... they only inform ... The combined MIND decides".
"""
from __future__ import annotations

import asyncio
import time

import pytest

import core.cognition.a_decision_asked_of_her_mind as mind
import core.cognition.asking_her_sources as sources
from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind
from core.cognition.asking_her_sources import LIBRARY, MEMORY, MODEL, WEB, Told, asked, choice_read, told_about, wonder

pytestmark = pytest.mark.unit


@pytest.fixture
def her_sources(monkeypatch):
    """Evidence sources that record each lookup."""
    heard: list[tuple[str, str]] = []

    def source(name: str, says: str):
        async def answer(question, about):
            heard.append((name, question))
            return [Told(question, name, f"{name}'s answer", says, time.time())]
        return answer

    monkeypatch.setattr(sources, "_ASKS", {LIBRARY: source(LIBRARY, "An encyclopedia says this."),
                                           MEMORY: source(MEMORY, "She remembers this."),
                                           MODEL: source(MODEL, "Her model says this."),
                                           WEB: source(WEB, "A page says this.")})
    return heard


def test_a_question_collects_evidence_in_source_order_and_keeps_provenance(her_sources) -> None:
    told = asyncio.run(asked("What is a fork in a board game?"))
    assert [t.source for t in told] == [WEB, LIBRARY, MEMORY]
    assert [name for name, _q in her_sources] == [WEB, LIBRARY, MEMORY]
    assert [t.words for t in told_about("What is a fork in a board game?")] == [t.words for t in told]
    # Asked again, it is what she was told before: no source is asked a second time.
    asyncio.run(asked("What is a fork in a board game?"))
    assert len(her_sources) == 3


def test_a_source_that_does_not_answer_in_its_time_or_breaks_holds_nothing_up(her_sources, monkeypatch) -> None:
    async def slow(question, about):
        await asyncio.sleep(5)
        return []

    async def broken(question, about):
        raise RuntimeError("the lane is away")

    monkeypatch.setitem(sources._ASKS, WEB, slow)
    monkeypatch.setitem(sources._ASKS, LIBRARY, broken)
    monkeypatch.setitem(sources.WITHIN_S, WEB, 0.05)
    told = asyncio.run(asked("What does en passant mean?"))
    assert [t.source for t in told] == [MEMORY]


def test_a_narrower_cached_lookup_cannot_satisfy_a_broader_one(her_sources) -> None:
    question = "Why does the sky look red at sunset?"
    assert [t.source for t in asyncio.run(asked(question, sources=(LIBRARY,)))] == [LIBRARY]
    assert [t.source for t in asyncio.run(asked(question))] == [WEB, LIBRARY, MEMORY]
    assert [name for name, _q in her_sources] == [LIBRARY, WEB, LIBRARY, MEMORY]
    assert [t.source for t in asyncio.run(asked(question, sources=(MEMORY, MODEL)))] == [MEMORY]
    assert [name for name, _q in her_sources] == [LIBRARY, WEB, LIBRARY, MEMORY]


def test_historical_model_words_are_excluded_from_retrieval(her_sources) -> None:
    question = "What causes a tide?"
    sources._kept(lambda record: {**record, "questions": [{
        "question": question, "sources": [MODEL],
        "told": [{"question": question, "source": MODEL, "where": "model", "words": "A draft", "at": 0.0}],
    }]})
    assert told_about(question) == []
    assert [t.source for t in asyncio.run(asked(question))] == [WEB, LIBRARY, MEMORY]


def test_a_question_asked_in_other_words_is_found_by_meaning_or_not_at_all(monkeypatch) -> None:
    """Found again by her encoder's nearest kept question where it stands out from the rest, never by shared words."""
    import numpy as np

    import core.cognition.evidence_relevance as relevance

    kept = [f"question {i}" for i in range(12)]
    sources._kept(lambda record: {**record, "questions": [
        {"question": q, "told": [{"question": q, "source": WEB, "where": "w", "words": f"answer {i}", "at": 0.0}]}
        for i, q in enumerate(kept)]})
    rng = np.random.default_rng(0)
    base = rng.standard_normal((12, 16))

    def vectors(texts):
        if texts[0] == "the same as question 3, said otherwise":
            return [base[3] + 0.01 * rng.standard_normal(16), *base]
        return [rng.standard_normal(16), *base]

    monkeypatch.setattr(relevance, "vectors_if_ready", vectors)
    assert [t.words for t in told_about("the same as question 3, said otherwise")] == ["answer 3"]
    assert told_about("something nobody asked") == []


def test_she_wonders_only_inside_her_running_mind_and_one_question_at_a_time(her_sources, monkeypatch) -> None:
    from core.container import ServiceContainer

    assert wonder("What is a pin?") is False  # off her loop

    async def without_her_workspace() -> bool:
        return wonder("What is a pin?")

    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    assert asyncio.run(without_her_workspace()) is False

    monkeypatch.setattr(ServiceContainer, "get",
                        classmethod(lambda cls, name, default=None: object() if name == "global_workspace" else default))

    async def in_her_mind() -> tuple[bool, bool, list[Told]]:
        first = wonder("What is a pin?")
        second = wonder("What is a skewer?")  # another is out: it comes again if it still matters
        await asyncio.sleep(0.05)
        return first, second, told_about("What is a pin?")

    first, second, told = asyncio.run(in_her_mind())
    assert first is True and second is False and [t.source for t in told] == [WEB, LIBRARY, MEMORY]


@pytest.fixture
def her_reading(monkeypatch):
    """Her model reading choices: the form it is given is the choices themselves."""
    asked_with: list[type] = []

    async def ask_her_model(prompt, schema, max_tokens, *, router=None):
        asked_with.append(schema)
        return schema(does="+ New Game", does_not=["Resign"], because="A new game begins from there.")

    async def no_web(question, about):
        return []

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", ask_her_model)
    monkeypatch.setitem(sources._ASKS, WEB, no_web)
    return asked_with


def test_a_choice_is_read_by_her_model_within_the_choices_themselves(her_reading) -> None:
    from pydantic import ValidationError

    decision = Asked(kind="which control leads on, read", options=("Resign", "Analyze", "+ New Game"),
                     situation={"application": "A Board App"}, key="A Board App|play a game")
    read = asyncio.run(sources.read_a_choice(decision))
    assert read["does"] == "+ New Game" and read["does_not"] == ["Resign"]
    assert choice_read(decision)["does"] == "+ New Game"
    # What it may answer is held to the choices by the form, not read out of its words.
    with pytest.raises(ValidationError):
        her_reading[0](does="Quit")


def test_a_decision_left_open_is_read_and_the_reading_is_heard_and_decides_nothing(her_reading, monkeypatch) -> None:
    """LIVE 29 November 2026 a practice game's pursuit asked which control led on, every 34 s for 14 minutes, and
    nothing she had could say; nothing was asked of anyone else.

    Her model's reading of the choices is its judgement of them, and Bryan, 30 November 2026: "as a consultant, yes", and
    never "the authority or deciding factor". What gets her on where nothing speaks for a control is what she has seen
    the controls lead to (core/skills/screen_pursuit_what_a_control_led_to.py)."""
    kind = "which control leads on, in a test"
    own = ("her memory of her own decisions", "her sense of what can be done", "what she was told")
    monkeypatch.setattr(mind, "_ANSWERERS", {key: held for key, held in mind._ANSWERERS.items() if key[0] in own})
    wondered: list[str] = []
    monkeypatch.setattr(sources, "wonder_about_a_choice", lambda asked: wondered.append(asked.kind) or True)
    decision = Asked(kind=kind, options=("Resign", "Analyze", "+ New Game"), situation={"application": "A Board App"},
                     key="A Board App|play a game")
    first = asyncio.run(ask_her_mind(decision))
    assert first.chosen is None and wondered == [kind]
    asyncio.run(sources.read_a_choice(decision))
    second = asyncio.run(ask_her_mind(decision))
    told = next(a for a in second.answers if a.faculty == "what she was told")
    # A view, never a choice ruled out, and on its own never the choice.
    assert told.favours == {"+ New Game": 1.0, "Resign": -1.0} and not told.rules_out
    assert second.chosen is None
    # What else she knows decides, against the reading where they differ.
    @mind.answers("what she has seen of it", kinds=(kind,))
    def what_she_has_seen_of_it(_asked):
        return mind.Answer("what she has seen of it", {"Resign": 0.4}, because="it has led there")

    seen = asyncio.run(ask_her_mind(decision))
    assert {a.faculty for a in seen.answers} >= {"what she was told", "what she has seen of it"}
    assert seen.chosen == "Resign"
    # It is scored by what came of the choice, and her memory of what came of it holds against the choice there.
    mind.came_of_it(seen, "+ New Game", False)
    assert mind.worth_of(kind, "what she was told") < 0.5
    third = asyncio.run(ask_her_mind(decision))
    memory = next(a for a in third.answers if a.faculty == "her memory of her own decisions")
    assert memory.favours["+ New Game"] < 0
