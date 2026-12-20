"""What a person tells her to look up in the chat is looked up, a step at a time, and nothing of theirs goes with it
(core/agency/look_ups_asked_for.py, interface/routes/chat_desktop_evidence.py).

19 December 2026. Since the 11th only a question standing by itself could leave the chat, beside a thing named to the binder
("look up the Humber Bridge"). "Look up who painted Guernica" was searched for by neither, and the planner that works out "look
up who painted it and tell me when he died" was joined to nothing a person types. What the change of the 11th stopped is
stopped still, and the rows for it are here beside what now goes out.
"""
from __future__ import annotations

import asyncio

import pytest

from core.agency import look_ups_asked_for as asked_for
from core.agency.look_ups_asked_for import LookUp, look_each_up, look_ups_asked_for
from core.agency.steps_worked_out import Given, WorkedOut

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _grammar(monkeypatch):
    from core.language.english_grammar import prewarm_english_grammar

    if not prewarm_english_grammar():
        pytest.skip("no parser of English here")
    # No planner, unless a test gives one: what is read here is what one act names.
    monkeypatch.setattr(asked_for, "_in_steps", lambda said, catalog: ())


@pytest.mark.parametrize(("said", "query"), [
    ("Look up the Humber Bridge.", "the Humber Bridge"),
    ("Can you look up the population of Lagos?", "the population of Lagos"),
    ("Please look up who painted Guernica.", "who painted Guernica"),
    ("Google who painted Guernica.", "who painted Guernica"),
    ("Find out how tall the Shard is.", "how tall the Shard is"),
    ("I'm doing a quiz. Look up the largest lake in Africa.", "the largest lake in Africa"),
    ("Who painted Nighthawks? Look it up.", "Who painted Nighthawks"),
    ("Look up the weather in Paris tomorrow.", "the weather in Paris tomorrow"),
    ("Look up the Humber Bridge, the Forth Bridge and the Tay Bridge.", "the Humber Bridge, the Forth Bridge and the Tay Bridge"),
    ("Look up Paris, Texas.", "Paris, Texas"),
    ("Look up the biography of CC Sabathia.", "the biography of CC Sabathia"),
])
def test_what_one_act_names_is_what_is_looked_up(said: str, query: str) -> None:
    assert look_ups_asked_for(said) == (LookUp(query),)


@pytest.mark.parametrize("said", [
    # Of the person, or of her.
    "Look up my sister's address.", "Find out what our landlord paid for the house.", "Look up the code you gave me yesterday.",
    "Find out who keeps calling me.", "Look up how much we owe.", "Search for mine.", "Look up yours.", "Find out about ours.",
    # Told not to, the long way and the short.
    "Don't look up the Forth Bridge.", "Do not google the Antikythera mechanism.", "Never search the web for anything about Dana.",
    "Look up the Forth Bridge, but don't use the web.",
    # Something else asked beside it.
    "Look up the Forth Bridge and email the answer to Priya.", "Search for the Forth Bridge, then email it to Sam.",
    "Look up the Forth Bridge, then post it on Reddit.", "Look up the Forth Bridge, then tweet it.",
    "Look up the Forth Bridge; forward it to Sam.", "Look up the Tay Bridge, tag Sam.",
    # Told, not asked; quoted; an address; somebody who is not named.
    "Dana's biopsy came back bad. Look it up.", "Look up “the merger closes on Friday”.", "Look up ~/contracts/acme.pdf.",
    "Google http://10.0.0.4/admin and tell me what it says.", "Google him.", "Look up where he lives.",
    # No look-up is asked for.
    "I looked up the population of Reykjavik yesterday.", "She told me to look up the Forth Bridge.", "What do you think of Middlemarch?",
    "Check my unread mail and show the latest four.", "What is on our customer schedule?",
])
def test_nothing_goes_out_where_any_of_it_is_not_for_anybody_to_read(said: str) -> None:
    assert look_ups_asked_for(said) == ()


class _Searches:
    """An ability that takes what it looks up in ``query``, where what it reads is written for anybody."""

    def __init__(self, source: str) -> None:
        from typing import Annotated

        from pydantic import create_model

        from core.runtime.argument_types import InquiryContent

        self.input_model = create_model("_In", query=(Annotated[str, InquiryContent(source)], ...))


def _planned(monkeypatch, *steps: Given, still_open: str = "", sources: dict[str, str] | None = None) -> tuple[LookUp, ...]:
    from core.agency import steps_worked_out

    monkeypatch.undo()
    monkeypatch.setattr(steps_worked_out, "steps_worked_out", lambda said, catalog, **_: WorkedOut(tuple(steps), still_open))
    kinds = {"searches": "public_web", "library": "local_corpus", **(sources or {})}
    return asked_for._in_steps("as planned", {name: _Searches(source) for name, source in kinds.items()})


_WHO = Given("searches", "who painted it", {"query": "who painted it"})
_WHEN = Given("searches", "when he died", {}, {"query": (0, "who_it_was:who painted it")}, (0,), put_in={"query": "when {} died"})


def test_the_web_reader_admits_the_registered_public_query_field() -> None:
    from core.skills.local_reference import LocalReferenceSearchSkill
    from core.skills.web_search import EnhancedWebSearchSkill

    assert asked_for._public_web_query_field(EnhancedWebSearchSkill) == "query"
    assert asked_for._public_web_query_field(LocalReferenceSearchSkill) is None


def test_a_plan_of_look_ups_is_looked_up_in_its_order(monkeypatch) -> None:
    assert _planned(monkeypatch, _WHO, _WHEN) == (LookUp("who painted it"), LookUp("when {} died", 0, "who painted it"))
    assert _planned(monkeypatch, Given("library", "the Forth Bridge", {"query": "the Forth Bridge"})) == ()
    assert _planned(monkeypatch, _WHO, Given("library", "the Forth Bridge", {"query": "the Forth Bridge"})) == ()


def test_a_plan_with_anything_else_in_it_sends_nothing(monkeypatch) -> None:
    mail = Given("mail", "find the note from Sam", {"query": "the note from Sam"})
    assert _planned(monkeypatch, _WHO, mail, sources={"mail": "their_mail"}) == ()
    assert _planned(monkeypatch, _WHO, still_open="Which Sam?") == ()
    constrained = Given("searches", "the Forth Bridge", {"query": "the Forth Bridge", "limit": 2})
    assert _planned(monkeypatch, _WHO, constrained) == ()
    # What it takes is something a step gave, and not whoever its pages say it was.
    path = Given("searches", "what it says", {}, {"query": (0, "path")}, (0,), put_in={"query": "what {} says"})
    assert _planned(monkeypatch, _WHO, path) == ()


@pytest.mark.asyncio
async def test_an_explicit_search_dependency_waits_while_independent_reads_proceed(monkeypatch):
    release = asyncio.Event()
    started = asyncio.Event()
    sent = []

    async def look(place, query):
        sent.append(query)
        if place == 0:
            await release.wait()
        if place == 2:
            started.set()
        return []

    planned = _planned(
        monkeypatch, _WHO,
        Given("searches", "the Forth Bridge", {"query": "the Forth Bridge"}, after=(0,)),
        Given("searches", "the Humber Bridge", {"query": "the Humber Bridge"}),
    )
    browsing = asyncio.create_task(look_each_up(planned, look))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert sent == ["who painted it", "the Humber Bridge"]
    finally:
        release.set()
        await browsing
    assert sent[-1] == "the Forth Bridge"


def test_what_a_plan_would_look_up_is_held_to_the_same(monkeypatch) -> None:
    said = "Look up who painted it and tell me when he died."
    monkeypatch.setattr(asked_for, "_in_steps", lambda *_: (LookUp("who painted it"), LookUp("when our lease ends")))
    assert look_ups_asked_for(said) == ()
    monkeypatch.setattr(asked_for, "_in_steps", lambda *_: (LookUp("who painted it"), LookUp("when {} died", 0, "who painted it")))
    assert len(look_ups_asked_for(said)) == 2


def _looked(monkeypatch, name: str | None) -> list[str]:
    from core.search import who_it_was

    def who(asked: str, result: dict) -> str:
        assert asked == "who painted it" and result["results"] == [{"url": "a page"}]
        if name is None:
            raise ValueError("they do not agree")
        return name

    monkeypatch.setattr(who_it_was, "who_the_pages_say", who)
    asked: list[str] = []

    async def look(place: int, query: str) -> list[dict[str, str]]:
        asked.append(query)
        return [{"url": "a page"}] if place == 0 else []

    asyncio.run(look_each_up((LookUp("who painted it"), LookUp("when {} died", 0, "who painted it"), LookUp("the Forth Bridge")), look))
    return asked


def test_a_second_question_is_put_once_the_first_has_come_to_a_name(monkeypatch) -> None:
    asked = _looked(monkeypatch, "Pablo Picasso")
    assert sorted(asked[:2]) == ["the Forth Bridge", "who painted it"], "what waits for nobody is not held up"
    assert asked[2:] == ["when Pablo Picasso died"]


@pytest.mark.asyncio
async def test_a_failed_search_does_not_cancel_an_independent_read():
    async def look(place, query):
        sent.append(query)
        if place == 0:
            raise OSError("Source read interrupted")
        await asyncio.sleep(0)
        completed.append(query)
        return []

    sent, completed = [], []
    await look_each_up((
        LookUp("who painted it"),
        LookUp("when {} died", 0, "who painted it"),
        LookUp("the Forth Bridge"),
    ), look)
    assert sent == ["who painted it", "the Forth Bridge"]
    assert completed == ["the Forth Bridge"]


def test_where_the_pages_name_nobody_the_second_question_is_not_put(monkeypatch) -> None:
    assert sorted(_looked(monkeypatch, None)) == ["the Forth Bridge", "who painted it"]


def test_what_she_is_told_to_google_is_planned_as_what_is_asked(monkeypatch) -> None:
    given = []
    monkeypatch.setattr(asked_for, "_in_steps", lambda said, _catalog: given.append(said) or (LookUp("who invented the saxophone"),))
    look_ups_asked_for("Google who invented the saxophone and tell me where he was born.")
    look_ups_asked_for("Look up who invented the saxophone and tell me where he was born.")
    assert given == ["You should google who invented the saxophone and tell me where he was born.",
                     "Look up who invented the saxophone and tell me where he was born."]


@pytest.mark.parametrize(("said", "full"), [
    ("Look up the capital of Mongolia and tell me how many people live there.",
     "Look up the capital of Mongolia and tell me how many people live in the capital of Mongolia."),
    ("Look up the Alps and tell me what grows there.", "Look up the Alps and tell me what grows in the Alps."),
    ("Look up the Forth Bridge and tell me how many trains there are.", None),
    ("Put it there and tell me when you are done.", None),
])
def test_a_question_about_there_names_the_place(said: str, full: str | None) -> None:
    from core.language.questions_in_full import in_full

    assert in_full(said) == (full or said)


async def _turn(monkeypatch, said: str, *, on_disk: bool = False) -> tuple[list[str], list[dict[str, str]]]:
    """One turn of the chat's reading of the world, with her library empty and one page for every search."""
    from core.conversation import what_the_world_says as world
    from core.conversation.turn_evidence_custody import (
        bind_turn_evidence_custody,
        turn_world_sources,
    )
    from interface.routes import chat_capability_inventory
    from interface.routes import chat_desktop_evidence as route

    sent: list[str] = []

    async def skill(name, params, *, objective, extra_context=None, **_kwargs):
        assert name == "web_search" and extra_context["effect_scope"] == "read_only_external_io"
        sent.append(params["query"])
        return {"ok": True, "results": [{"url": f"https://example.org/{len(sent)}", "title": params["query"], "text": f"About {params['query']}."}]}

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(world, "_from_corpus", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(world, "_judge", lambda _asked, sources, **_kwargs: list(sources))
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (False, "", None))
    monkeypatch.setattr(route, "_about_the_world_now", lambda message, seeks: False)
    monkeypatch.setattr(route, "_its_evidence_is_on_her_disk", lambda _: on_disk)
    with bind_turn_evidence_custody(session_id="look-ups", turn_id=said):
        await route._what_the_world_says_for_the_turn(said, said, session_id="look-ups")
        return sent, list(turn_world_sources())


@pytest.mark.asyncio
async def test_the_chat_searches_for_what_it_is_told_to_look_up(monkeypatch) -> None:
    sent, sources = await _turn(monkeypatch, "Look up who painted Guernica.")
    assert sent == ["who painted Guernica"]
    assert [one["location"] for one in sources] == ["https://example.org/1"]


@pytest.mark.asyncio
async def test_the_chat_looks_up_a_second_question_about_whoever_the_first_came_to(monkeypatch) -> None:
    from core.search import who_it_was

    monkeypatch.setattr(asked_for, "_in_steps", lambda *_: (LookUp("who painted it"), LookUp("when {} died", 0, "who painted it")))
    monkeypatch.setattr(who_it_was, "who_the_pages_say", lambda asked, result: "Pablo Picasso")
    sent, sources = await _turn(monkeypatch, "Look up who painted it and tell me when he died.")
    assert sent == ["who painted it", "when Pablo Picasso died"]
    assert len(sources) == 2, "she is shown what each of them found"


@pytest.mark.asyncio
@pytest.mark.parametrize("said", [
    "Look up my sister's address.",
    "Don't look up the Forth Bridge.",
    "Look up the Forth Bridge and email it to Sam.",
    "Look up the Tay Bridge, cc Priya.",
    "Search the web for the Tay Bridge, bcc Priya.",
    "Look up the Tay Bridge and cc Priya.",
])
async def test_the_chat_sends_out_nothing_it_was_not_told_to(monkeypatch, said: str) -> None:
    assert (await _turn(monkeypatch, said))[0] == []


@pytest.mark.asyncio
async def test_what_is_on_her_disk_is_not_looked_up_on_the_web(monkeypatch) -> None:
    assert (await _turn(monkeypatch, "Look up the settings file.", on_disk=True))[0] == []


@pytest.mark.parametrize("said", ["Don't look up the Humber Bridge.", "Look up the Humber Bridge but don't use the web."])
def test_no_plan_is_made_of_a_request_that_says_what_not_to_do(said: str) -> None:
    from core.agency.steps_worked_out import steps_worked_out

    assert steps_worked_out(said, {"searches": _Searches("public_web")}) is None
