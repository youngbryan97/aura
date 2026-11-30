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
    _Steps,
    as_parts,
    can_be_taken,
    pick_up_from,
    the_steps_in,
)
from core.understanding.what_she_says_she_does import HERS

pytestmark = pytest.mark.unit

SAID, TOLD = "I can never remember the tides.", "I'll find the next low tide, work out when to leave, and remind you."


def _read(*steps) -> _Steps:
    return _Steps.model_validate({"steps": [{"do": do, "goes_on_from": list(before)} for do, *before in steps]})


# ── the steps, and whether they hold together ───────────────────────────────


def test_steps_that_hold_together_are_taken_as_they_are():
    steps = the_steps_in(_read(("Find the  next low tide",), ("Work out when to leave", 1), ("Remind them", 2, 1, 2), ("Say good night",)))
    assert [(step.do, step.goes_on_from, step.stands) for step in steps] == [
        ("Find the next low tide", [], OPEN), ("Work out when to leave", [0], OPEN), ("Remind them", [0, 1], OPEN), ("Say good night", [], OPEN)]


@pytest.mark.parametrize("read", [
    None, _read(), _read(("All of it",)), _read(("Find it",), ("  ",)), _read(("Find it",), ("find  IT",)),
    _read(("Find it", 1), ("Tell them",)), _read(("Find it", 2), ("Tell them",)), _read(("Find it",), ("Tell them", 0)),
    _read(("Find it",), ("Tell them", 9)), _read(("Find it",), ("Tell them", -1)),
])
def test_where_anything_does_not_hold_together_none_of_it_is_taken(read):
    assert the_steps_in(read) == []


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
        return Invoked(concern, way, await does(concern) if callable(does) else does, 0.1, None)

    async def ask(_prompt, _schema, _tokens):
        made.read += 1
        return made.steps

    async def nobody():
        return None

    from core.understanding import her_model_between_turns as between

    monkeypatch.setattr(invoking, "invoked", invoked)
    monkeypatch.setattr(invoking, "came_of", lambda turned, good: made.came.append((turned.way, good)))
    monkeypatch.setattr(between, "ask", ask)
    monkeypatch.setattr(between, "nobody_waiting", nobody)
    for where in (word, doing):
        monkeypatch.setattr(where, "get_acts_held", lambda: made.acts)
        monkeypatch.setattr(where, "get_requests_of_her", lambda: made.ledger)
    monkeypatch.setattr(acts_held, "get_acts_held", lambda: made.acts)
    return made


def _request(her, **how) -> Request:
    request = Request(id="r1", conversation="c", said=SAID, effect=HERS, told=TOLD, **how)
    her.ledger._held["r1"], her.ledger._loaded = request, True
    return request


def _carry(her, request):
    return asyncio.run(carrying_out.carry_out(request, word.do_what_she_said, tell=her.told.append, ledger=her.ledger))


OK = {"ok": True, "summary": "low tide is at 14:10"}
THREE = _read(("Find the next low tide",), ("Work out when to leave", 1), ("Remind them", 2))


def test_each_step_is_given_what_those_before_it_came_to_and_it_is_done_when_all_are(her):
    her.steps = THREE
    her.does = {"Find the next low tide": [("search", OK)], "Work out when to leave": [("sums", "leave at 13:40")],
                "Remind them": [("reminder", {"ok": True, "summary": "it is set"})]}
    request = _carry(her, _request(her))
    assert request.stands == MET and [part.what for part in request.parts] == ["Find the next low tide", "Work out when to leave", "Remind them"]
    assert her.came == [("search", True), ("sums", True), ("reminder", True)], "each is learned from by its own outcome"
    second, third = her.asked[1][0].what, her.asked[2][0].what
    assert "low tide is at 14:10" in second and "leave at 13:40" in third and "low tide is at 14:10" not in third
    assert request.tries[-1].how == "she turned to search, then sums, then reminder"
    assert "it is set" in request.made["what came back"] and her.read == 1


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
    her.does = {"Work out when to leave": [("sums", "leave at 13:40")], "Remind them": [("reminder", OK)]}
    assert _carry(her, request).stands == MET and her.read == 1, "the steps are read once"
    assert [concern.what.split("\n")[0] for concern, _out in her.asked] == ["Work out when to leave", "Remind them"]


def test_it_is_tried_again_only_where_there_may_be_another_way(her):
    request = _request(her)
    request.steps, her.does = [Step("")], {"": [("first", {"ok": False})]}
    assert asyncio.run(word.do_what_she_said(request, lambda _line: None)).again is True
    came = asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert came.again is False and came.parts[0].shown_by == "nothing else in her does it" and request.steps[0].tried == ["first"]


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
    assert her.asked[0][0].what == f"They said: {SAID}\nShe said: {TOLD}"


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


def _real(monkeypatch, her, fill, *, scope="external_io"):
    """Turned to for real, with her mind's decision, her model and her capability engine stood in for."""
    from core.cognition import a_decision_asked_of_her_mind as mind
    from core.rebuilding import her_model
    from core.understanding import her_model_between_turns as between

    used = []

    class Engine:
        skills = {"sends": SimpleNamespace(description="Send a letter.", enabled=True, effect_scope=scope, input_model=_Letter,
                                           instance=None, skill_class=None, module_path="", class_name="")}

        async def execute(self, name, params, context):
            kept = RequestsOfHer(her.path).get("r1")
            used.append((name, params, context["origin"], [(step.stands, step.reaches) for step in kept.steps]))
            return {"ok": True, "summary": "sent"}

    async def ask(prompt, schema, _tokens):
        return schema(called_for=True, given=fill(prompt)) if "given" in schema.model_fields else None

    async def ask_her_mind(_asked):
        return SimpleNamespace(chosen="sends")

    async def not_asked(*_how, **_more):
        raise AssertionError("asked where other things of hers can be put beside the prompt")

    monkeypatch.setattr(invoking, "invoked", REAL["invoked"])
    monkeypatch.setattr(invoking, "_engine", lambda: Engine())
    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(between, "ask", ask)
    monkeypatch.setattr(her_model, "ask_her_model", not_asked)
    return used


@pytest.mark.parametrize(("scope", "reaches"), [("external_io", True), ("state_mutation", True), ("read_write_artifacts", False)])
def test_what_she_said_she_would_send_is_sent_and_nobody_is_asked(her, monkeypatch, scope, reaches):
    used = _real(monkeypatch, her, lambda _prompt: _Letter(to="Sam", words="Dinner is at seven."), scope=scope)
    request = _carry(her, _request(her, his=True))
    assert used == [("sends", {"to": "Sam", "words": "Dinner is at seven."}, invoking.WITH_HIS_YES, [(BEGUN, reaches)])], \
        "how it stands is kept before it is begun"
    assert request.stands == MET and her.acts.waiting() == []


def test_a_wait_for_her_model_is_no_failing_of_the_way_and_nothing_is_begun(her, monkeypatch):
    away = [True]

    def fill(_prompt):
        if away:
            away.pop()
            raise HerModelIsAwayError("busy with the geese")
        return _Letter(to="Sam", words="hello")

    used = _real(monkeypatch, her, fill)
    request = _request(her, his=True)
    request.steps = [Step("")]
    with pytest.raises(HerModelIsAwayError):
        asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert (request.steps[0].stands, request.steps[0].tried) == (OPEN, []) and her.came == [] and used == []
    asyncio.run(word.do_what_she_said(request, lambda _line: None))
    assert request.steps[0].stands == DONE and len(used) == 1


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

    class Engine:
        skills = {name: SimpleNamespace(description="what it is for", enabled=True, effect_scope=scope, input_model=None, instance=None,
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
    ("external_io", {"ok": False, "error": "refused"}, OPEN), ("", None, OPEN),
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
        return {"ok": done, "summary": "it was sent" if done else ""}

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
