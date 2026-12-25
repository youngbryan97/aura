"""What she said she would do is done in the steps it takes, each once, and is done when all of them are.

It had been one part of her turned to, and done when that came back done: "I'll look up the tides and remind you" was done
once the tides had been looked up. Every request, reply and result here is made up.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from core.cognition import invoking_herself as invoking
from core.cognition.worked_apart import DeferredWork, Worked
from core.cognition.invoking_herself import AWay, Concern, Invoked
from core.rebuilding.her_model import HerModelIsAwayError
from core.skills.where_it_goes import Place
from core.understanding import acts_held, carrying_out
from core.understanding import doing_what_he_said_yes_to as doing
from core.understanding import steps_of_a_promise as stepping
from core.understanding.acts_held import ActsHeld
from core.understanding.carriers import turning_to_herself as word
from core.understanding.requests_of_her import MET, PARTLY, UNMET, Request, RequestsOfHer, Step
from core.understanding.steps_of_a_promise import (
    BEGUN,
    DONE,
    MAY_BE_DONE,
    OPEN,
    WAITS,
    as_parts,
    can_be_taken,
    pick_up_from,
    the_steps_in,
    what_she_undertakes,
)
from core.understanding.what_she_says_she_does import HERS

pytestmark = pytest.mark.unit

SAID, TOLD = "I can never remember the tides.", "I'll find the next low tide, work out when to leave, and remind you."


def _read(*steps) -> list[Step]:
    """Steps as they are read: what each is, and the numbers of those it goes on from, where the first is 1."""
    return [Step(do, [one - 1 for one in before]) for do, *before in steps] if len(steps) > 1 else []


# ── the steps, read from what she said ──────────────────────────────────────


@pytest.fixture(autouse=True)
def no_encoder(monkeypatch):
    """Whichever tests ran before, it is not loaded: what it reads is in test_telling_them_what_came_of_it_is_no_step_of_its_own."""
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda _texts: [])


@pytest.mark.parametrize(("said", "undertakes"), [
    (TOLD, ["Find the next low tide", "Work out when to leave", "Remind you"]),
    ("Sure. I'll look up the tides and then I'll remind you at six.", ["Look up the tides", "Then remind you at six"]),
    ("Let me look into that and get back to you.", ["Look into that", "Get back to you"]),
    ("I'm going to read the report, summarise it and email it to Sam.", ["Read the report", "Summarise it", "Email it to Sam"]),
    ("I will water the fern. I'll feed the cat too.", ["Water the fern", "Feed the cat too"]),
    ("I'll look into it.", ["Look into it"]),
    # What they share goes with the last, and the first says nothing alone.
    ("I'll find and send the letter.", ["Find and Send the letter"]),
    # What somebody else does is none of hers, and neither is what is joined to it.
    ("I'll check the oven while you set the table.", ["Check the oven while you set the table"]),
    ("I'll check the oven and you can set the table and light the candles.", ["Check the oven"]),
    # What she likes, says she does or has done, or says she will not do, she does not undertake.
    ("I love gardens and I grow beans.", []), ("I looked it up and wrote it down.", []), ("You'll look it up and tell me.", []),
    ("We'll look it up together.", []), ("I won't look it up.", []), ("Let him look it up.", []), ("I went to find it.", []),
    ("Find the lowest price and write it down.", []), ("", []), ("  ", []),
])
def test_what_she_undertakes_is_read_from_its_grammar(said, undertakes):
    assert what_she_undertakes(said) == undertakes


@pytest.mark.parametrize(("set_herself", "undertakes"), [
    ("Find the lowest price and write it down.", ["Find the lowest price", "Write it down"]),
    ("Learn how kites fly.", ["Learn how kites fly"]),
    ("I'll read the kite book and draw a kite.", ["Read the kite book", "Draw a kite"]),
    ("The history of kites", []), ("You find it and write it down.", []),
])
def test_what_she_set_herself_is_what_she_tells_herself_to_do(set_herself, undertakes):
    assert what_she_undertakes(set_herself, hers=True) == undertakes


def test_each_step_goes_on_from_the_one_before_and_where_there_is_one_there_are_none():
    assert [(step.do, step.goes_on_from, step.stands) for step in the_steps_in(TOLD)] == [
        ("Find the next low tide", [], OPEN), ("Work out when to leave", [0], OPEN), ("Remind you", [1], OPEN)]
    for said in ("I'll look into it.", "I'll find and send the letter.", "I love gardens.", "I'll look it up. I'll look it up."):
        assert the_steps_in(said) == []


def test_where_there_is_no_parser_there_is_one_step(monkeypatch):
    from core.language import english_grammar

    monkeypatch.setattr(english_grammar, "parse", lambda _text: None)
    assert what_she_undertakes(TOLD) == [] and the_steps_in(TOLD) == []


def test_the_steps_are_read_with_nothing_that_could_ask_a_model():
    import ast
    import inspect

    used = {node.module for node in ast.walk(ast.parse(inspect.getsource(stepping))) if isinstance(node, ast.ImportFrom)}
    assert used <= {"__future__", "collections.abc", "graphlib", "typing", "core.understanding.requests_of_her", "core.language.english_grammar",
                    "core.understanding.telling_what_came_of_it"}


def test_a_step_is_taken_once_all_it_goes_on_from_is_done():
    steps = [Step("a", stands=DONE), Step("b", [0]), Step("c", [1]), Step("d"), Step("e", [0], stands=MAY_BE_DONE), Step("f", [4])]
    assert [step.do for step in can_be_taken(steps)] == ["b", "d"], "what may be done is not done, for what goes on from it"


def test_how_each_stands_is_told_and_only_what_is_done_is_met():
    steps = [Step("a", stands=DONE, way="x"), Step("b", stands=MAY_BE_DONE), Step("c", [1]), Step("d", tried=["y"]), Step("e", stands=WAITS, says="it waits")]
    told = {part.what: (part.stands, part.shown_by) for part in as_parts(steps)}
    assert told["a"] == ("met", "x came back done") and told["b"][0] == "unknown" and "may have been done" in told["b"][1]
    assert told["c"] == ("unmet", "what it goes on from is not done") and told["d"] == ("unmet", "y did not come back done")
    assert told["e"] == ("unmet", "it waits")


@pytest.mark.parametrize(("step", "waiting", "stands"), [
    (Step("a", stands=BEGUN, reaches=True), False, MAY_BE_DONE), (Step("a", stands=BEGUN), False, OPEN),
    (Step("a", stands=WAITS), True, WAITS), (Step("a", stands=WAITS), False, MAY_BE_DONE),
    (Step("a", stands=DONE, reaches=True), False, DONE), (Step("a", stands=MAY_BE_DONE), False, MAY_BE_DONE),
])
def test_where_nothing_is_being_done_for_it_what_could_have_been_done_outside_is_not_open(step, waiting, stands):
    pick_up_from([step], waiting=waiting)
    assert step.stands == stands


# ── taking them ─────────────────────────────────────────────────────────────


@pytest.fixture
def her(monkeypatch, tmp_path):
    """Her ledger and the acts that wait, what she turns to for each concern, and what the steps are read as."""
    made = SimpleNamespace(ledger=RequestsOfHer(tmp_path / "requests.json"), acts=ActsHeld(tmp_path / "acts.json"), asked=[], came=[],
                           steps=None, does={}, path=tmp_path / "requests.json", read=0, told=[])

    async def invoked(concern, *, leaving_out=frozenset()):
        made.asked.append((concern, leaving_out))
        step = concern.what.split("\n")[0]
        way, does = next(((way, does) for way, does in made.does.get(step, made.does.get("", [])) if way not in leaving_out), (None, None))
        if way is None:
            return None
        result = await does(concern) if callable(does) else does
        if isinstance(result, DeferredWork):
            return Invoked(concern, way, None, 0.1, None, deferral=result.admission)
        return Invoked(concern, way, result, 0.1, None)

    def read(_said, *, hers=False):
        made.read += 1
        return [Step(one.do, list(one.goes_on_from)) for one in made.steps or []]

    async def nobody():
        return None


    monkeypatch.setattr(invoking, "invoked", invoked)
    monkeypatch.setattr(invoking, "came_of", lambda turned, good: made.came.append((turned.way, good)))
    monkeypatch.setattr(stepping, "the_steps_in", read)
    from core.understanding import her_model_between_turns as between

    monkeypatch.setattr(between, "nobody_waiting", nobody)
    for where in (word, doing):
        monkeypatch.setattr(where, "get_acts_held", lambda: made.acts)
        monkeypatch.setattr(where, "get_requests_of_her", lambda: made.ledger)
    monkeypatch.setattr(acts_held, "get_acts_held", lambda: made.acts)
    return made


def _request(her, **how) -> Request:
    if len(her.steps or []) > 1 and "steps" not in how and "tries" not in how:
        how["steps"] = [Step(step.do, list(step.goes_on_from)) for step in her.steps]
    request = Request(id="r1", conversation="c", said=SAID, effect=HERS, told=TOLD, **how)
    her.ledger._held["r1"], her.ledger._loaded = request, True
    return request


def _carry(her, request):
    return asyncio.run(carrying_out.carry_out(request, word.do_what_she_said, tell=her.told.append, ledger=her.ledger))


OK = {"ok": True, "summary": "low tide is at 14:10"}
THREE = _read(("Find the next low tide",), ("Work out when to leave", 1), ("Remind them", 2))
WHEN_TO_LEAVE = Worked("mathematics", "departure time", "leave at 13:40", "subtract 30 minutes from 14:10")


def test_a_picture_summary_cannot_complete_or_repeat_a_save_without_the_picture_receipt(her):
    her.does = {"": [("image_gen", {"ok": True, "summary": "Saved a PNG.", "effect_verified": True})]}
    request = _request(her, his=True, steps=[Step("", generated_image="/data/generated_images/gen_old.png")])
    for _ in range(2):
        result = asyncio.run(word.do_what_she_said(request, lambda _line: None))
        assert request.steps[0].stands == MAY_BE_DONE and not result.again
        assert not request.steps[0].generated_image
    assert not her.came and len(her.asked) == 1


def test_each_step_is_given_what_those_before_it_came_to_and_it_is_done_when_all_are(her):
    her.steps = THREE
    her.does = {"Find the next low tide": [("search", OK)], "Work out when to leave": [("sums", WHEN_TO_LEAVE)],
                "Remind them": [("reminder", {"ok": True, "summary": "it is set"})]}
    request = _carry(her, _request(her))
    assert request.stands == MET and [part.what for part in request.parts] == ["Find the next low tide", "Work out when to leave", "Remind them"]
    assert her.came == [("search", True), ("sums", True), ("reminder", True)], "each is learned from by its own outcome"
    second, third = her.asked[1][0].what, her.asked[2][0].what
    assert "low tide is at 14:10" in second and "leave at 13:40" in third and "low tide is at 14:10" not in third
    assert request.tries[-1].how == "she turned to search, then sums, then reminder"
    assert "it is set" in request.made["what came back"] and her.read == 0


def test_one_step_done_is_not_all_of_it_done(her):
    her.steps = THREE
    her.does = {"Find the next low tide": [("search", OK)]}
    request = _carry(her, _request(her))
    assert request.stands == PARTLY and [part.stands for part in request.parts] == ["met", "unmet", "unmet"]
    assert [concern.what.split("\n")[0] for concern, _out in her.asked] == ["Find the next low tide", "Work out when to leave"]


def test_what_goes_on_from_one_that_is_not_done_is_not_begun_and_the_rest_is(her):
    her.steps = _read(("Find it",), ("Use what was found", 1), ("Something else",))
    her.does = {"Find it": [("search", {"ok": False, "error": "no"})], "Something else": [("other", OK)], "Use what was found": [("use", OK)]}
    request = _carry(her, _request(her))
    assert [part.stands for part in request.parts] == ["unmet", "unmet", "met"] and ("use", True) not in her.came


@pytest.mark.parametrize("reference", [-1, 300, False, "1", None])
def test_an_invalid_saved_dependency_cannot_unlock_work_or_supply_a_result(her, reference):
    steps = [Step("Corrupt receipt", [reference], stands=DONE, says="unbound result"),
             Step("Use that receipt", [0]), Step("Independent work"), Step("Old work", stands=DONE)]
    her.does = {"Use that receipt": [("use", OK)], "Independent work": [("other", OK)]}
    request = _carry(her, _request(her, steps=steps))
    assert [part.stands for part in request.parts] == ["unknown", "unknown", "met", "met"]
    assert her.came == [("other", True)]
    assert "unbound result" not in request.made["what came back"]


def test_cycles_cannot_supply_evidence_but_a_valid_forward_dependency_can(her):
    steps = [Step("Cycle", [1], stands=DONE), Step("Other cycle member", [0], stands=DONE),
             Step("Depends on cycle", [1]), Step("Use result", [4]), Step("Compute result")]
    her.does = {"Depends on cycle": [("cycle", OK)], "Use result": [("use", OK)], "Compute result": [("sums", WHEN_TO_LEAVE)]}
    request = _carry(her, _request(her, steps=steps))
    assert [part.stands for part in request.parts] == ["unknown", "unknown", "unknown", "met", "met"]
    assert her.came == [("sums", True), ("use", True)]


def test_a_done_flag_cannot_skip_an_unsettled_ancestor():
    steps = [Step("Await observation", stands=MAY_BE_DONE), Step("Calculate", [0], stands=DONE), Step("Report", [1])]
    assert can_be_taken(steps) == []
    assert [part.stands for part in as_parts(steps)] == ["unknown", "unknown", "unmet"]


def test_a_step_that_is_not_done_is_tried_another_way_and_one_that_is_done_is_never_taken_again(her):
    her.steps = _read(("Find it",), ("Tell them", 1))
    her.does = {"Find it": [("first", {"ok": False}), ("second", OK)], "Tell them": [("says", OK)]}
    request = _carry(her, _request(her))
    assert request.stands == MET and her.came == [("first", False), ("second", True), ("says", True)]
    _carry(her, request)
    assert len(her.came) == 3, "gone on with again, there is nothing left to take"


def test_after_a_restart_what_was_done_is_not_done_again_and_the_rest_is(her):
    her.steps = THREE
    her.does = {"Find the next low tide": [("search", OK)]}
    _carry(her, _request(her))
    again = RequestsOfHer(her.path)
    request = again.get("r1")
    assert [step.stands for step in request.steps] == [DONE, OPEN, OPEN] and request.steps[1].goes_on_from == [0]
    her.ledger, her.asked = again, []
    her.does = {"Work out when to leave": [("sums", WHEN_TO_LEAVE)], "Remind them": [("reminder", OK)]}
    assert _carry(her, request).stands == MET and her.read == 0, "the admitted steps survive the restart"
    assert [concern.what.split("\n")[0] for concern, _out in her.asked] == ["Work out when to leave", "Remind them"]


@pytest.mark.parametrize("retry_after", [None, 300.0])
def test_admission_deferral_survives_restart_without_undoing_progress(her, monkeypatch, retry_after):
    from core.agency import what_she_could_do
    from core.understanding import requests_of_her

    async def send_when_admitted(concern):
        await concern.begins("reminder", "external_communication")
        return {"ok": False, "status": "deferred", "input_dispatched": False, "retry_after_s": retry_after}

    her.steps = _read(("Find the time",), ("Send the reminder", 1))
    her.does = {"Find the time": [("search", OK)], "Send the reminder": [("reminder", send_when_admitted)]}
    request = _carry(her, _request(her))
    assert request.stands == PARTLY
    assert her.came == [("search", True)]
    assert len(her.asked) == 2
    assert request.steps[1].stands == OPEN and not request.steps[1].tried
    assert request.parts[1].stands == "unknown"
    assert request.parts[1].shown_by == "The runtime deferred this step."
    assert not request.exhausted_basis

    her.ledger = RequestsOfHer(her.path)
    restored = her.ledger.get(request.id)
    assert restored.deferred_until == request.deferred_until
    assert restored.can_resume_admission(explicit=True) is (retry_after is None)
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: her.ledger)

    async def carry_on(_request):
        return None

    assert what_she_could_do.left_unmet(carry_on) == []
    if retry_after is not None:
        with monkeypatch.context() as clock:
            clock.setattr(requests_of_her.time, "time", lambda: restored.deferred_until + 1)
            assert [option.id for option in what_she_could_do.left_unmet(carry_on)] == ["carry_on:r1"]
    her.does["Send the reminder"] = [("reminder", {"ok": True, "summary": "sent"})]
    assert _carry(her, restored).stands == MET
    assert restored.deferred_until is None
    assert her.came == [("search", True), ("reminder", True)]


def test_deferred_exact_step_resumes_when_its_resource_is_released(her, monkeypatch):
    from core.agency import what_she_could_do
    from core.cognition import worked_apart as worker
    from core.runtime.control_plane import AdmissionRequest, PressureSnapshot, ResourceAdmissionController, WorkClass
    from core.understanding import requests_of_her

    pressure = PressureSnapshot(memory_percent=20.0)
    controller = ResourceAdmissionController(pressure_provider=lambda: pressure)
    monkeypatch.setattr(controller, "_pressure_cache_s", 0.0)
    monkeypatch.setattr("core.runtime.service_access.optional_service", lambda _name: controller)
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: her.ledger)

    async def run_engine(_engine, _given, *, within_s):
        assert within_s > 0
        return WHEN_TO_LEAVE

    monkeypatch.setattr(worker, "_run_worker", run_engine)

    async def compute(_concern):
        return await worker.worked_apart("mathematics", {}, within_s=2.0)

    async def carry_on(request):
        await carrying_out.carry_out(request, word.do_what_she_said, tell=lambda _line: None, ledger=her.ledger)

    her.steps = _read(("Find the time",), ("Work out when to leave", 1))
    her.does = {"Find the time": [("search", OK)], "Work out when to leave": [("sums", compute)]}
    occupying = asyncio.run(controller.acquire(AdmissionRequest(
        owner="another calculation", work_class=WorkClass.EXACT_COMPUTE, lane="specialist_cpu",
        timeout_s=0.0, lease_ttl_s=60.0,
    )))
    assert occupying.admitted
    waiting = _carry(her, _request(her))
    assert waiting.stands == PARTLY and waiting.waiting_for_admission
    assert not waiting.steps[1].tried

    her.ledger = RequestsOfHer(her.path)
    restored = her.ledger.get(waiting.id)
    assert restored.deferred_capacity == waiting.deferred_capacity
    assert what_she_could_do.left_unmet(carry_on) == []

    asyncio.run(controller.release(occupying.lease_id))
    pressure = PressureSnapshot(memory_percent=94.0)
    assert what_she_could_do.left_unmet(carry_on) == []
    pressure = PressureSnapshot(memory_percent=20.0)
    (resumption,) = what_she_could_do.left_unmet(carry_on)
    assert controller.status()["active_leases"] == []
    asyncio.run(resumption.does())
    assert restored.stands == MET and restored.deferred_capacity is None
    assert her.came == [("search", True), ("sums", True)]


def test_it_is_tried_again_only_where_there_may_be_another_way(her):
    request = _request(her)
    request.steps, her.does = [Step("")], {"": [("first", {"ok": False})]}
    assert asyncio.run(word.do_what_she_said(request, lambda _line: None)).again is True
    came = asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert came.again is False and came.parts[0].shown_by == "no untried capability was established for this step" and request.steps[0].tried == ["first"]


def test_closed_between_two_steps_the_first_is_kept_as_done(her):
    """What chooses who takes the next can take a while, and nothing has been begun of it."""
    kept = []

    async def closed(_concern):
        kept.extend((step.stands, step.says) for step in RequestsOfHer(her.path).get("r1").steps)
        raise asyncio.CancelledError

    her.steps = _read(("Find it",), ("Tell them", 1))
    her.does = {"Find it": [("search", OK)], "Tell them": [("says", closed)]}
    with pytest.raises(asyncio.CancelledError):
        _carry(her, _request(her))
    assert kept == [(DONE, "low tide is at 14:10"), (OPEN, "")]


def test_while_one_waits_for_his_word_nothing_else_is_begun_though_it_could_be(her):
    her.steps = _read(("Join it",), ("Something else",))
    her.does = {"Join it": [("joins", _held)], "Something else": [("other", OK)]}
    request = _carry(her, _request(her, his=True))
    assert [step.stands for step in request.steps] == [WAITS, OPEN] and len(her.asked) == 1


def test_where_it_is_one_step_it_is_as_it_was(her):
    her.steps = _read(("All of it",))
    her.does = {"": [("first", {"ok": False}), ("second", OK)]}
    request = _carry(her, _request(her))
    assert request.stands == MET and [part.what for part in request.parts] == [stepping.ALL_OF_IT] == [word.TASK]
    assert [left for _concern, left in her.asked] == [frozenset(), frozenset({"first"})]
    assert her.asked[0][0].what == f"They said: {SAID}"


def test_one_begun_before_its_steps_were_kept_goes_on_as_one_step_leaving_out_what_was_tried(her):
    from core.understanding.requests_of_her import Try

    her.steps, her.does = THREE, {"": [("first", OK), ("second", OK)]}
    request = _carry(her, _request(her, stands=UNMET, tries=[Try(at=1.0, how="she turned to first")]))
    assert her.read == 0 and request.stands == MET and her.came == [("second", True)]


def test_what_its_steps_are_is_not_said_aloud_or_logged(her, caplog):
    """LIVE 30 November 2026, found before it was loaded: what is said between tries named each part, and is spoken."""
    her.steps = _read(("Read the green ledger",), ("Say what it says", 1))
    her.does = {"Read the green ledger": [("first", {"ok": False}), ("second", {"ok": True, "summary": "forty-one geese"})]}
    with caplog.at_level(logging.DEBUG):
        request = _carry(her, _request(her))
    assert her.told == ["Trying again for what is missing."] and request.stands == PARTLY
    for words in ("green ledger", "forty-one geese", "low tide", "never remember"):
        assert words not in caplog.text


# ── how far she may go, and what may have been done ─────────────────────────


@pytest.mark.parametrize("steps", [None, THREE])
def test_for_him_every_step_may_be_done_with_any_part_of_her(her, steps):
    her.steps, her.does = steps, {"": [("way", OK)]}
    _carry(her, _request(her, his=True))
    assert len(her.asked) == (3 if steps else 1)
    for concern, _out in her.asked:
        assert not concern.for_somebody_else and concern.no_more_than == "" and concern.hold is not None


@pytest.mark.parametrize("steps", [None, THREE])
def test_for_somebody_else_no_step_may_do_more_than_write_what_she_makes(her, steps):
    her.steps, her.does = steps, {"": [("way", OK)]}
    _carry(her, _request(her, his=False))
    assert len(her.asked) == (3 if steps else 1)
    for concern, _out in her.asked:
        assert concern.for_somebody_else and concern.no_more_than == word.NO_MORE_THAN and concern.hold is not None


class _Letter(BaseModel):
    to: str
    words: str


REAL = {"invoked": invoking.invoked}


def _real(monkeypatch, her, *, scope="external_io"):
    """Turned to for real, with her mind's decision, her model and her capability engine stood in for."""
    from core.cognition import a_decision_asked_of_her_mind as mind
    from core.rebuilding import her_model

    used = []

    class Engine:
        skills = {"sends": SimpleNamespace(description="Send a letter.", enabled=True, effect_scope=scope, input_model=_Letter,
                                           instance=None, skill_class=None, module_path="", class_name="",
                                           own_words=frozenset({"words"}))}

        async def execute(self, name, params, context):
            kept = RequestsOfHer(her.path).get("r1")
            used.append((name, params, context["origin"], [(step.stands, step.reaches) for step in kept.steps]))
            return {"ok": True, "effect_verified": True, "summary": "sent"}

    async def ask_her_mind(_asked):
        return SimpleNamespace(chosen="sends")

    async def not_asked(*_how, **_more):
        raise AssertionError("asked where other things of hers can be put beside the prompt")

    monkeypatch.setattr(invoking, "invoked", REAL["invoked"])
    monkeypatch.setattr(invoking, "_engine", lambda: Engine())
    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(her_model, "ask_her_model", not_asked)
    return used


@pytest.mark.parametrize(("scope", "reaches"), [("external_io", True), ("state_mutation", True), ("read_write_artifacts", False)])
def test_what_she_said_she_would_send_is_sent_and_nobody_is_asked(her, monkeypatch, scope, reaches):
    used = _real(monkeypatch, her, scope=scope)
    asked = _request(her, his=True)
    asked.said = "Sam wants to know when dinner is."
    asked.steps = [Step("Send the reply", skill_arguments={"sends": {"to": "Sam", "words": "Dinner is at seven."}})]
    request = _carry(her, asked)
    assert used == [("sends", {"to": "Sam", "words": "Dinner is at seven."}, invoking.WITH_HIS_YES, [(BEGUN, reaches)])], \
        "how it stands is kept before it is begun"
    assert request.stands == MET and her.acts.waiting() == []


@pytest.mark.parametrize("told", ["I'll write to Robin.", TOLD])
def test_somebody_only_she_named_is_not_written_to(her, monkeypatch, told):
    """What she told them is hers, and her model wrote it. A name in that and nowhere else may be made up."""
    used = _real(monkeypatch, her)
    asked = _request(her, his=True)
    asked.said, asked.told = "Sam wants to know when dinner is.", told
    request = _carry(her, asked)
    assert used == [] and her.acts.waiting() == [] and request.stands != MET
    # Earlier unstructured prose can be evidence but does not bind a recipient.
    asked.steps = [Step("Find who is cooking", stands=DONE, says="Robin is cooking"), Step("Write to them", [0])]
    asyncio.run(word.do_what_she_said(asked, lambda _line: None))
    assert used == []


def test_each_step_is_held_beside_what_each_way_is_for_by_its_own_words(her):
    her.steps, her.does = THREE, {"": [("way", OK)]}
    _carry(her, _request(her))
    assert [concern.to_do for concern, _out in her.asked] == ["Find the next low tide", "Work out when to leave", "Remind them"]
    one = Request(id="r2", conversation="c", said=SAID, effect=HERS, told="I'll look into it for you. It is a nice day.")
    assert word._to_be_done(one, Step("")) == SAID
    one.told = "Leave it with me."
    assert word._to_be_done(one, Step("")) == SAID


def test_unbound_promised_step_stays_open_without_waiting_on_generation(her, monkeypatch):
    used = _real(monkeypatch, her)
    request = _request(her, his=True)
    request.said, request.steps = "Say hello to Sam.", [Step("")]
    asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert (request.steps[0].stands, request.steps[0].tried) == (OPEN, []) and her.came == [] and used == []

def test_only_what_raised_it_asks_to_be_told_of_is_raised_and_somebodys_words_stay_out_of_the_log(monkeypatch, caplog):
    async def breaks(_concern):
        raise HerModelIsAwayError("busy with the geese")

    async def mind(_asked):
        return SimpleNamespace(chosen="a way")

    from core.cognition import a_decision_asked_of_her_mind as asked

    monkeypatch.setattr(asked, "ask_her_mind", mind)
    way = (AWay("a way", "what it is for", breaks),)
    with caplog.at_level(logging.DEBUG):
        assert asyncio.run(invoking.invoked(Concern("a thought", "a kind", private=True), offered=way)).found is None
    assert "geese" not in caplog.text and "HerModelIsAwayError" in caplog.text
    with pytest.raises(HerModelIsAwayError):
        asyncio.run(invoking.invoked(Concern("a thought", "a kind", let_out=(HerModelIsAwayError,)), offered=way))


def test_a_skill_says_it_is_begun_as_it_is_used_and_is_not_used_where_that_cannot_be_kept(monkeypatch):
    order = []

    class EmptyInput(BaseModel):
        pass

    class Engine:
        skills = {name: SimpleNamespace(description="what it is for", enabled=True, effect_scope=scope, input_model=EmptyInput, instance=None,
                                        skill_class=None, module_path="", class_name="") for name, scope in (("reads", "read_only"), ("sends", "external_io"))}

        async def execute(self, name, _params, _context):
            order.append(f"used {name}")
            return {"ok": True, "summary": "done"}

    async def begins(name, does):
        order.append(f"begins {name}, {does}")

    async def no_room(_name, _does):
        raise OSError("no room")

    monkeypatch.setattr(invoking, "_engine", lambda: Engine())
    for name in ("reads", "sends"):
        asyncio.run(invoking._a_skill(name)(Concern("x", "a kind", "a task", no_more_than="read_only", begins=begins)))
    assert order == ["begins reads, read_only", "used reads"], "one that is refused is not begun"
    with pytest.raises(OSError):
        asyncio.run(invoking._a_skill("reads")(Concern("x", "a kind", begins=no_room)))
    assert order == ["begins reads, read_only", "used reads"]


BEYOND = [("external_io", True), ("state_mutation", True), ("read_write_artifacts", False)]


@pytest.mark.parametrize(("does", "reaches"), BEYOND)
def test_one_cut_off_that_could_do_more_than_write_what_she_makes_is_never_done_again(her, does, reaches):
    async def closed(concern):
        await concern.begins("sends", does)
        raise asyncio.CancelledError

    her.steps, her.does = _read(("Send it",), ("Say so", 1)), {"Send it": [("sends", closed)]}
    with pytest.raises(asyncio.CancelledError):
        _carry(her, _request(her, his=True))
    her.ledger = RequestsOfHer(her.path)
    request, her.asked = her.ledger.get("r1"), []
    assert (request.steps[0].stands, request.steps[0].reaches) == (BEGUN, reaches)
    her.does = {"Send it": [("again", OK)], "Say so": [("says", OK)]}
    _carry(her, request)
    taken = [concern.what.split("\n")[0] for concern, _out in her.asked]
    assert taken == ([] if reaches else ["Send it", "Say so"])
    assert request.parts[0].stands == ("unknown" if reaches else "met")


@pytest.mark.parametrize(("does", "found", "stands"), [
    ("external_io", None, MAY_BE_DONE), ("state_mutation", None, MAY_BE_DONE), ("read_write_artifacts", None, OPEN),
    ("external_io", {"ok": True, "manual_reconciliation_required": True}, MAY_BE_DONE),
    ("external_io", {"ok": True, "summary": "claimed success", "effect_verified": False, "input_dispatched": True}, MAY_BE_DONE),
    ("external_io", {"ok": True, "summary": "claimed success", "effect_verified": False, "input_dispatched": False}, OPEN),
    ("external_io", {"ok": True, "summary": "adapter accepted the input"}, MAY_BE_DONE),
    ("external_io", {"ok": False, "error": "refused"}, MAY_BE_DONE),
    ("external_io", {"ok": False, "retry_safe": True}, OPEN),
    ("external_io", {"ok": False, "input_dispatched": False}, OPEN), ("", None, OPEN),
])
def test_one_that_ran_out_of_time_may_have_been_done_and_no_other_way_is_tried(her, does, found, stands):
    async def runs_out(concern):
        if does:
            await concern.begins("sends", does)
        return found

    her.steps, her.does = _read(("Send it",), ("Something else",)), {"Send it": [("sends", runs_out)], "Something else": [("other", OK)]}
    request = _request(her, his=True)
    came = asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert request.steps[0].stands == stands and request.steps[1].stands == DONE and came.again is (stands == OPEN)
    if stands == MAY_BE_DONE:
        assert her.came == [("other", True)], "an unobserved effect supplies no success or failure sample"
    her.does = {"Send it": [("another", OK)]}
    asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert request.steps[0].stands == (DONE if stands == OPEN else MAY_BE_DONE)


# ── with an act that waits for Bryan ────────────────────────────────────────


async def _held(concern):
    return await concern.hold("joins", {"to": "the desk"}, "what it is for", "external_io", (Place("a network", "network:a"),))


def _waiting(her):
    her.steps = _read(("Read the page",), ("Send what it says", 1), ("Note that it was sent", 2))
    her.does = {"Read the page": [("reads", OK)], "Send what it says": [("joins", _held)], "Note that it was sent": [("notes", OK)]}
    return _carry(her, _request(her, his=True))


def test_where_a_step_waits_for_his_word_nothing_after_it_is_begun_and_it_is_not_taken_another_way(her):
    request = _waiting(her)
    (act,) = her.acts.waiting()
    assert [step.stands for step in request.steps] == [DONE, WAITS, OPEN] and request.stands == PARTLY
    assert act.code in request.parts[1].shown_by and len(her.asked) == 2
    _carry(her, request)
    assert len(her.asked) == 2 and [step.stands for step in request.steps] == [DONE, WAITS, OPEN]


@pytest.mark.parametrize("done", [True, False])
def test_his_yes_to_it_is_that_step_done_or_not_and_the_rest_is_still_to_do(her, monkeypatch, done):
    request, told = _waiting(her), []

    async def does(_skill, _params, **_how):
        return {"ok": done, "effect_verified": done, "input_dispatched": done,
                "summary": "it was sent" if done else ""}

    async def tell(one):
        told.append(one.stands)

    monkeypatch.setattr(invoking, "do_as_held", does)
    (act,) = her.acts.waiting()
    taken = asyncio.run(her.acts.take(act.id, act.digest))
    assert asyncio.run(doing.he_said_yes(taken, tell)) is done
    assert [step.stands for step in request.steps] == [DONE, DONE if done else OPEN, OPEN] and told == [PARTLY]
    assert [step.do for step in can_be_taken(request.steps)] == ["Note that it was sent" if done else "Send what it says"]


def test_she_is_closed_as_it_is_done_and_it_is_not_done_again(her):
    request = _waiting(her)
    (act,) = her.acts.waiting()
    asyncio.run(her.acts.take(act.id, act.digest))
    her.acts, her.ledger, her.asked = ActsHeld(her.acts._path), RequestsOfHer(her.path), []
    request = her.ledger.get("r1")
    _carry(her, request)
    assert [step.stands for step in request.steps] == [DONE, MAY_BE_DONE, OPEN] and her.asked == [] and her.acts.waiting() == []


@pytest.mark.parametrize(("verified", "requires_reconciliation"), [(True, False), (False, False), (True, True)])
def test_approval_continues_only_from_a_checked_effect(her, monkeypatch, verified, requires_reconciliation):
    request = _waiting(her)
    (act,) = her.acts.waiting()
    assert request.steps[1].held_act_id == act.id
    assert RequestsOfHer(her.path).get(request.id).steps[1].held_act_id == act.id
    told = []

    async def execute(_skill, _params, **_scope):
        return {"ok": True, "effect_verified": verified, "result": {
            "summary": "it was sent", "manual_reconciliation_required": requires_reconciliation,
        }}

    async def tell(current):
        told.append(current.stands)

    def resume(current):
        return carrying_out.begin(
            current, tell=lambda _line: None, told=tell, ledger=her.ledger, carrier=word.do_what_she_said,
        )

    monkeypatch.setattr(invoking, "do_as_held", execute)

    async def approve():
        taken = await her.acts.take(act.id, act.digest)
        done = await doing.he_said_yes(taken, tell, resume=resume)
        if task := carrying_out._UNDER_WAY.get(request.id):
            await task
        return done

    completed = verified and not requires_reconciliation
    assert asyncio.run(approve()) is completed
    expected = [DONE, DONE, DONE] if completed else [DONE, MAY_BE_DONE, OPEN]
    assert [step.stands for step in request.steps] == expected
    assert told == ([MET] if completed else [PARTLY])


def test_restart_recovers_the_exact_approved_result_before_continuing_work(her, monkeypatch):
    request = _waiting(her)
    (act,) = her.acts.waiting()
    assert request.steps[1].held_act_id == act.id
    dispatches, told = [], []

    async def execute(_skill, _params, **_scope):
        dispatches.append(act.id)
        return {"ok": True, "effect_verified": True, "summary": "the checked result"}

    async def tell(current):
        told.append(current.stands)

    async def interrupt(_snapshot):
        raise OSError("Work storage unavailable after the action settled")

    async def approve():
        taken = await her.acts.take(act.id, act.digest)
        return await doing.he_said_yes(taken, tell)

    monkeypatch.setattr(invoking, "do_as_held", execute)
    with monkeypatch.context() as failure:
        failure.setattr(her.ledger, "_write_snapshot", interrupt)
        with pytest.raises(OSError, match="Work storage unavailable"):
            asyncio.run(approve())
    assert request.steps[1].stands == WAITS and told == []
    her.ledger, her.acts = RequestsOfHer(her.path), ActsHeld(her.acts._path)
    restored = her.ledger.get(request.id)
    assert restored.steps[1].stands == WAITS

    async def restart():
        assert await doing.restore_held_act_outcomes(her.ledger, restored)
        assert not await doing.restore_held_act_outcomes(her.ledger, restored)
        assert restored.steps[1].stands == DONE
        assert restored.steps[1].says == "the checked result"
        assert restored.held_act_continuation == act.id
        assert await carrying_out.take_up_what_was_left(tell=lambda _: None, told=tell, ledger=her.ledger) == [restored]
        await carrying_out._UNDER_WAY[restored.id]

    her.does["Note that it was sent"] = [("notes", OK)]
    asyncio.run(restart())
    assert restored.stands == MET and told == [MET]
    assert dispatches == [act.id]
    assert not RequestsOfHer(her.path).get(restored.id).held_act_continuation


def test_on_her_own_time_she_leaves_one_with_no_step_she_could_take(her, monkeypatch):
    import time

    from core.agency import what_she_could_do as could
    from core.understanding import requests_of_her

    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: her.ledger)
    request = _request(her, stands=PARTLY, changed_at=time.time())

    async def carry_on(_request):
        return None

    for steps, offered in (([], 1), ([Step("a", stands=DONE), Step("b", [0])], 1), ([Step("a", stands=MAY_BE_DONE), Step("b", [0])], 0)):
        request.steps = steps
        assert len(could.left_unmet(carry_on)) == offered, steps


def test_an_admitted_request_can_use_its_native_read_contract_after_handoff(her, monkeypatch):
    from core.capability_engine import SkillMetadata
    from core.cognition import a_decision_asked_of_her_mind as mind
    from core.skills.file_operation import FileOperationSkill

    skill = FileOperationSkill
    meta = SkillMetadata(name=skill.name, description=skill.description, input_model=skill.input_model,
                         skill_class=skill, effect_scope="state_mutation")
    calls = []

    async def execute(name, arguments, context):
        calls.append((name, arguments, context))
        return {"ok": True, "summary": "The requested lines"}

    engine = SimpleNamespace(skills={skill.name: meta}, execute=execute)
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    monkeypatch.setattr(invoking, "invoked", REAL["invoked"])

    async def choose(asked):
        assert asked.situation["observed_calls"] == (skill.name,)
        return SimpleNamespace(chosen=skill.name)

    monkeypatch.setattr(mind, "ask_her_mind", choose)
    request = _request(her, his=True)
    request.effect = "on_machine"
    request.said = "Read /tmp/Notes.txt lines 2 through 4"
    assert _carry(her, request).stands == MET
    assert len(calls) == 1
    name, arguments, context = calls[0]
    assert name == skill.name and context["origin"] == invoking.WITH_HIS_YES
    assert arguments["path"] == "/tmp/Notes.txt"
    assert (arguments["start_line"], arguments["end_line"]) == (2, 4)


@pytest.mark.parametrize(("effect", "his", "added"), [
    (HERS, True, []),
    ("on_machine", False, []),
    ("on_machine", True, ["Read a different file instead."]),
])
def test_a_promise_or_changed_request_cannot_supply_native_read_arguments(her, effect, his, added):
    request = _request(her, his=his, added=added)
    request.effect = effect
    request.said = "Read /tmp/Notes.txt"
    _carry(her, request)
    concern, _ = her.asked[0]
    assert concern.observed_request == ""
