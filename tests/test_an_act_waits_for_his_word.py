"""An act beyond what she may do for somebody's words waits for Bryan, and is done once, as shown, if he confirms it at
the Mac and in no other way.

Bryan, 29 November 2026: "for anything else, ask permission". Nothing here asks the Mac for anything: what asks it is
stood in for, and every act, request and input is made up.
"""
from __future__ import annotations

import ast
import asyncio
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.capabilities import the_owner_confirms as owner
from core.cognition import invoking_herself as invoking
from core.cognition.invoking_herself import Concern, Invoked
from core.skills.where_it_goes import SOMEWHERE, Place
from core.understanding import acts_held, carrying_out
from core.understanding import doing_what_he_said_yes_to as doing
from core.understanding.acts_held import DENIED, DOING, DONE, FAILED, UNKNOWN, WAITS, ActsHeld, HeldAct
from core.understanding.carriers import turning_to_herself as word
from core.understanding.requests_of_her import MET, SET_ASIDE, UNMET, Request, RequestsOfHer
from core.understanding.steps_of_a_promise import can_be_taken
from core.understanding.what_she_says_she_does import HERS

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {"to": "the desk", "words": "the blue gate is open", "times": 2}


@pytest.fixture
def held(monkeypatch, tmp_path):
    """Where acts are held, and the requests they are for."""
    from core.understanding import requests_of_her

    made = SimpleNamespace(path=tmp_path / "acts.json", ledger=RequestsOfHer(tmp_path / "requests.json"))
    made.acts = ActsHeld(made.path)
    monkeypatch.setattr(acts_held, "get_acts_held", lambda: made.acts)
    monkeypatch.setattr(word, "get_acts_held", lambda: made.acts)
    monkeypatch.setattr(doing, "get_acts_held", lambda: made.acts)
    for where in (doing, word, requests_of_her):
        monkeypatch.setattr(where, "get_requests_of_her", lambda: made.ledger)
    return made


def _hold(held, skill="sends", params=None, *, request_id="r1", scope="external_io", into=()) -> HeldAct:
    return asyncio.run(held.acts.hold(skill, params or INPUTS, what_for="what it is for", scope=scope, request_id=request_id, into=into))


# ── the Mac's own check ─────────────────────────────────────────────────────


class _Check:
    def __init__(self, can=True, says=True, *, answers=True):
        self.can, self.says, self.answers, self.ended, self.reason = can, says, answers, False, ""

    def canEvaluatePolicy_error_(self, _policy, _error):  # noqa: N802 - the system's name
        return self.can, None

    def evaluatePolicy_localizedReason_reply_(self, _policy, reason, reply):  # noqa: N802 - the system's name
        self.reason = reason
        if self.answers:
            # The system answers on a thread of its own.
            threading.Thread(target=lambda: reply(self.says, None)).start()

    def invalidate(self):
        self.ended = True


def _asked(monkeypatch, check, reason="let Aura do it", within_s=5.0):
    monkeypatch.setattr(owner, "_a_check", lambda: (check, 2))
    return asyncio.run(owner.the_owner_confirms(reason, within_s=within_s))


def test_only_the_systems_own_yes_is_one(monkeypatch):
    check = _Check(says=True)
    assert _asked(monkeypatch, check, "let Aura\n  do   it") is True and check.ended and check.reason == "let Aura do it"
    assert _asked(monkeypatch, _Check(says=1)) is True, "as the system's own yes comes through"
    for no in (False, 0, None, "yes", 2, object()):
        assert _asked(monkeypatch, _Check(says=no)) is False, no


def test_anything_but_an_answer_is_a_no(monkeypatch):
    check = _Check(answers=False)
    assert _asked(monkeypatch, check, within_s=0.05) is False and check.ended, "its window goes with it"
    assert _asked(monkeypatch, _Check(can=False)) is False
    assert _asked(monkeypatch, _Check(), "   ") is False, "nothing to say yes to"

    def gone():
        raise ImportError("no such thing on this Mac")

    monkeypatch.setattr(owner, "_a_check", gone)
    assert asyncio.run(owner.the_owner_confirms("let Aura do it")) is False


def test_each_check_is_new_and_no_unlocking_from_before_counts(monkeypatch):
    LocalAuthentication = pytest.importorskip("LocalAuthentication")
    first, policy = owner._a_check()
    second, _ = owner._a_check()
    # Nothing is asked of the Mac here: a check that is made and never evaluated shows no window.
    assert first is not second and policy == LocalAuthentication.LAPolicyDeviceOwnerAuthentication
    assert first.touchIDAuthenticationAllowableReuseDuration() == 0.0


# ── what is held ────────────────────────────────────────────────────────────


def test_what_is_held_is_the_act_as_it_was_and_the_same_one_once(held):
    params = {"to": ["the desk"]}
    act = _hold(held, params=params)
    params["to"].append("somebody else")
    assert act.params == {"to": ["the desk"]} and act.digest == acts_held.digest_of("sends", {"to": ["the desk"]})
    assert _hold(held, params={"to": ["the desk"]}).id == act.id, "the same act for the same request"
    assert _hold(held, params={"to": ["the desk"]}, request_id="r2").id != act.id
    assert _hold(held, params={"to": ["the door"]}).digest != act.digest
    assert len(held.acts.waiting()) == 3 and act.code == act.digest[:6].upper()


def test_an_act_that_goes_nowhere_new_is_known_as_it_was_before_places_were_part_of_one(held):
    """One that waited through the change still does, and his card for it still names it."""
    import hashlib

    written = json.dumps({"skill": "sends", "params": INPUTS}, sort_keys=True, ensure_ascii=False, allow_nan=False)
    assert acts_held.digest_of("sends", INPUTS) == hashlib.sha256(written.encode()).hexdigest() == _hold(held).digest
    kept = json.loads(held.path.read_text(encoding="utf-8"))
    del kept["acts"][0]["into"]
    held.path.write_text(json.dumps(kept), encoding="utf-8")
    assert [act.digest for act in ActsHeld(held.path).waiting()] == [acts_held.digest_of("sends", INPUTS)]


def test_what_cannot_be_shown_whole_is_not_held(held):
    assert _hold(held, params={"size": float("nan")}) is None and _hold(held, params={"it": object()}) is None
    assert held.acts.waiting() == []


def test_it_is_taken_once_by_its_own_digest_and_never_once_it_is_let_go(held):
    act, other = _hold(held), _hold(held, params={"to": "the door"})
    assert asyncio.run(held.acts.take(act.id, other.digest)) is None and asyncio.run(held.acts.take("none", act.digest)) is None
    taken = asyncio.run(held.acts.take(act.id, act.digest))
    assert taken.stands == DOING and taken.params == INPUTS
    assert asyncio.run(held.acts.take(act.id, act.digest)) is None
    assert asyncio.run(held.acts.deny(other.id, other.digest)).stands == DENIED
    assert asyncio.run(held.acts.take(other.id, other.digest)) is None


def test_many_at_once_take_it_once(held):
    act = _hold(held)

    async def all_at_once():
        return await asyncio.gather(*(held.acts.take(act.id, act.digest) for _ in range(20)))

    assert sum(one is not None for one in asyncio.run(all_at_once())) == 1


def test_changed_since_it_was_held_it_is_another_act(held):
    act = _hold(held)
    act.params["to"] = "somebody else"
    assert asyncio.run(held.acts.take(act.id, act.digest)) is None
    kept = json.loads(held.path.read_text(encoding="utf-8"))
    kept["acts"][0]["params"]["to"] = "somebody else"
    held.path.write_text(json.dumps(kept), encoding="utf-8")
    assert ActsHeld(held.path).waiting() == []


def test_across_a_restart_it_still_waits_and_one_being_done_is_not_done_again(held):
    waits, done = _hold(held), _hold(held, params={"to": "the door"})
    asyncio.run(held.acts.take(done.id, done.digest))
    again = ActsHeld(held.path)
    assert [act.id for act in again.waiting()] == [waits.id]
    assert again.get(done.id).stands == UNKNOWN and asyncio.run(again.take(done.id, done.digest)) is None
    assert again.for_request("r1").id == waits.id and again.for_request("") is None
    # Held again, its card says the one before may have been done.
    repeated = asyncio.run(again.hold("sends", {"to": "the door"}, scope="external_io", request_id="r1"))
    assert again.before(repeated) == UNKNOWN and again.before(waits) == ""


def test_where_it_cannot_be_kept_that_it_is_taken_it_is_not_done(held, monkeypatch):
    act = _hold(held)
    monkeypatch.setattr(held.acts, "_keep", lambda _act: (_ for _ in ()).throw(OSError("no room")))
    with pytest.raises(OSError):
        asyncio.run(held.acts.take(act.id, act.digest))
    assert held.acts.get(act.id).stands == WAITS


@pytest.mark.asyncio
async def test_cancelled_reservation_releases_the_act_after_storage_settles(held, monkeypatch):
    from core.runtime.lockdep import get_validator

    act = await held.acts.hold("sends", INPUTS, scope="external_io")
    keep = held.acts._keep
    loop = asyncio.get_running_loop()
    written = asyncio.Event()
    finish = threading.Event()

    def pause_after_write(revision):
        assert "understanding.acts_held" not in get_validator().held_names()
        saved = keep(revision)
        if revision.stands == DOING and not finish.is_set():
            loop.call_soon_threadsafe(written.set)
            assert finish.wait(5)
        return saved

    monkeypatch.setattr(held.acts, "_keep", pause_after_write)
    first = asyncio.create_task(held.acts.take(act.id, act.digest))
    try:
        await asyncio.wait_for(written.wait(), timeout=5)
        assert held.acts.get(act.id).stands == WAITS
        assert ActsHeld(held.path).get(act.id).stands == UNKNOWN
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert held.acts.get(act.id).stands == ActsHeld(held.path).get(act.id).stands == WAITS
    taken = await held.acts.take(act.id, act.digest)
    assert taken.stands == DOING
    assert await held.acts.take(act.id, act.digest) is None


# ── where it comes from ─────────────────────────────────────────────────────


def _engine(monkeypatch, **skills):
    used = []

    class Engine:
        async def execute(self, name, params, context):
            used.append((name, params, context))
            return dict(DONE_NOW)

    engine = Engine()
    engine.skills = {name: SimpleNamespace(description=f"what {name} is for", enabled=True, effect_scope=scope, input_model=None,
                                           instance=None, skill_class=None, module_path="", class_name="") for name, scope in skills.items()}
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    return engine, used


SCOPES = {"reads": "read_only", "keeps": "read_write_artifacts", "changes": "state_mutation", "desktop": "foreground_desktop_control",
          "sends": "external_io", "system": "privileged_mutation", "unsaid": ""}


def test_where_he_can_be_asked_everything_is_among_her_ways(monkeypatch):
    _engine(monkeypatch, **SCOPES)

    async def hold(*_act):
        return "held"

    def ways(**how):
        return {w.name for w in invoking.her_ways(Concern("a thought", "a kind", "a task", **how))} & set(SCOPES)

    assert ways() == ways(hold=hold) == ways(hold=hold, no_more_than=word.NO_MORE_THAN) == set(SCOPES)
    assert ways(no_more_than=word.NO_MORE_THAN) == {"reads", "keeps"}


DONE_NOW = {"ok": True, "effect_verified": True, "summary": "it came back done"}


def test_for_her_or_for_him_all_is_done_unasked_but_what_cannot_be_told(monkeypatch):
    """Bryan, 30 November 2026: "My yes should only be needed for a very select few things"; and, asked whether she should
    also run commands, install software and change the system without asking: "Yes to the question"."""
    from pydantic import BaseModel

    class NoInputs(BaseModel):
        pass

    engine, used = _engine(monkeypatch, **SCOPES)
    for registration in engine.skills.values():
        registration.input_model = NoInputs
    asked = []

    async def hold(*act):
        asked.append(act)
        return "held"

    monkeypatch.setattr(invoking, "_surely_for", lambda *_of: True)

    def turn_to(name, **how):
        return asyncio.run(invoking._a_skill(name)(Concern("a thought", "a kind", "a task", hold=hold, **how)))

    unasked = ["reads", "keeps", "changes", "desktop", "sends", "system"]
    assert [turn_to(name) for name in unasked] == [DONE_NOW] * 6 and asked == []
    assert [name for name, _params, _context in used] == unasked
    assert all(context["origin"] == invoking.WITH_HIS_YES and "authorised_effect_scope" not in context for _n, _p, context in used)
    assert turn_to("unsaid") == "held" and len(used) == 6
    assert asked == [("unsaid", {}, "what unsaid is for", "unknown", ())]

    # For somebody else, what is beyond what they may have of her is his to say.
    theirs = {"for_somebody_else": True, "no_more_than": word.NO_MORE_THAN}
    assert turn_to("keeps", **theirs) == DONE_NOW and used[-1][2]["origin"] == invoking.FOR_SOMEBODY_ELSE
    assert turn_to("sends", **theirs) == turn_to("system", **theirs) == "held" and len(used) == 7


def test_with_no_way_to_ask_him_what_is_beyond_is_not_done(monkeypatch):
    _engine_, used = _engine(monkeypatch, **SCOPES)
    assert asyncio.run(invoking._a_skill("sends")(Concern("a thought", "a kind", no_more_than=word.NO_MORE_THAN))) is None
    assert used == []


def _turns_to(monkeypatch, *each):
    asked, left = [], list(each)

    async def invoked(concern, *, leaving_out=frozenset()):
        asked.append(concern)
        turned = left.pop(0)
        found = await turned(concern) if callable(turned) else turned
        return Invoked(concern, "a way", found, 0.1, None)

    async def nobody(*_asked):
        return None

    from core.understanding import her_model_between_turns as between

    monkeypatch.setattr(invoking, "invoked", invoked)
    monkeypatch.setattr(between, "nobody_waiting", nobody)
    monkeypatch.setattr(between, "ask", nobody)  # so it is one step
    return asked


def _carried_out(held, request):
    return asyncio.run(carrying_out.carry_out(request, word.do_what_she_said, tell=lambda _line: None, ledger=held.ledger))


async def _held_by(concern):
    return await concern.hold("sends", INPUTS, "what it is for", "external_io", ())


def test_the_request_waits_with_it_and_nothing_else_is_tried(held, monkeypatch):
    asked = _turns_to(monkeypatch, _held_by)
    came: list[bool] = []
    monkeypatch.setattr(invoking, "came_of", lambda turned, good: came.append(good))
    admitted = held.ledger.asked("made up", effect=HERS, conversation="c", known_as="r1")
    admitted.told = "made up"
    request = _carried_out(held, admitted)
    (act,) = held.acts.waiting()
    assert request.stands == UNMET and len(asked) == 1 and act.request_id == "r1" and act.params == INPUTS
    assert act.code in request.tries[-1].came_to and act.code in request.parts[0].shown_by
    assert came == [], "nothing has come of it yet"
    # Gone on with, as she might on her own time, it still waits.
    request = _carried_out(held, request)
    assert len(asked) == 1 and held.acts.waiting() == [act]


def test_on_her_own_time_she_does_not_go_on_with_what_waits_for_him(held, monkeypatch):
    from core.agency import what_she_could_do as could

    request = Request(id="r1", conversation="c", said="made up", effect=HERS, stands=UNMET, changed_at=time.time())
    held.ledger._held["r1"], held.ledger._loaded = request, True

    async def carry_on(_request):
        return None

    assert [option.id for option in could.left_unmet(carry_on)] == ["carry_on:r1"]
    act = _hold(held)
    assert could.left_unmet(carry_on) == []
    asyncio.run(held.acts.deny(act.id, act.digest))
    assert [option.id for option in could.left_unmet(carry_on)] == ["carry_on:r1"]


# ── what comes of his answer ────────────────────────────────────────────────


def _waiting_request(held):
    request = Request(id="r1", conversation="c", said="made up", effect=HERS, stands=UNMET)
    held.ledger._held["r1"], held.ledger._loaded = request, True
    return request


def _yes(held, act):
    told = []

    async def tell(request):
        told.append(request.stands)

    taken = asyncio.run(held.acts.take(act.id, act.digest))
    return asyncio.run(doing.he_said_yes(taken, tell)), told


def test_it_is_done_as_shown_and_no_more_than_shown_and_is_told(held, monkeypatch):
    _engine_, used = _engine(monkeypatch, sends="external_io")
    request, act = _waiting_request(held), _hold(held)
    assert _yes(held, act) == (True, [MET])
    assert used == [("sends", INPUTS, {"origin": invoking.BY_HIS_WORD, "source": "invoking_herself",
                                       "authorised_effect_scope": "external_io", "objective": "an act he confirmed"})]
    assert held.acts.get(act.id).stands == DONE and request.made["what came back"] == "it came back done"
    assert request.tries[-1].how == "she turned to sends, with their yes"


@pytest.mark.parametrize("changed", ["now it does more", "it is off", "it is gone"])
def test_one_whose_skill_has_changed_since_is_not_done(held, monkeypatch, changed):
    engine, used = _engine(monkeypatch, desktop="foreground_desktop_control")
    request, act = _waiting_request(held), _hold(held, "desktop", scope="foreground_desktop_control")
    if changed == "now it does more":
        engine.skills["desktop"].effect_scope = "external_io"
    elif changed == "it is off":
        engine.skills["desktop"].enabled = False
    else:
        engine.skills.clear()
    assert _yes(held, act) == (False, [UNMET])
    assert used == [] and held.acts.get(act.id).stands == FAILED and request.parts[0].stands == "unmet"


def test_one_that_breaks_off_or_is_cut_short_may_have_been_done(held, monkeypatch):
    engine, _used = _engine(monkeypatch, sends="external_io")
    request = _waiting_request(held)

    async def breaks(*_how):
        raise RuntimeError("it broke")

    engine.execute = breaks
    act = _hold(held)
    assert _yes(held, act) == (False, [UNMET]) and held.acts.get(act.id).stands == UNKNOWN
    assert request.parts[0].stands == "unknown" and not can_be_taken(request.steps)

    async def cut_short(*_how):
        raise asyncio.CancelledError

    engine.execute = cut_short
    act = _hold(held, params={"to": "the door"})
    with pytest.raises(asyncio.CancelledError):
        _yes(held, act)
    assert ActsHeld(held.path).get(act.id).stands == UNKNOWN


def test_a_no_sets_the_request_aside_and_nothing_is_done(held, monkeypatch):
    _engine_, used = _engine(monkeypatch, sends="external_io")
    request, act = _waiting_request(held), _hold(held)
    denied = asyncio.run(held.acts.deny(act.id, act.digest))
    asyncio.run(doing.he_said_no(denied))
    assert request.stands == SET_ASIDE and used == [] and held.acts.waiting() == []


# ── answered only by him, on the card ───────────────────────────────────────


@pytest.fixture
def cards(held, monkeypatch):
    """The routes, the owner there to answer, and what the Mac was asked."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from interface.routes import held_acts as routes

    said = SimpleNamespace(owner=True, yes=True, asked=[], done=[], held=held, hold_up=None)

    def require(_request):
        if not said.owner:
            raise routes.HTTPException(status_code=403, detail="no")

    async def confirms(what, **_how):
        said.asked.append(what)
        if said.hold_up is not None:
            await said.hold_up()
        return said.yes

    async def does(act, _told, *, resume):
        assert callable(resume)
        said.done.append((act.id, act.params))
        await held.acts.came(act, True)
        return True

    monkeypatch.setattr(routes, "get_acts_held", lambda: held.acts)
    monkeypatch.setattr(routes, "_require_owner", require)
    monkeypatch.setattr(owner, "the_owner_confirms", confirms)
    monkeypatch.setattr(doing, "he_said_yes", does)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api")
    with TestClient(app) as client:
        said.client, said.routes = client, routes
        yield said


def _post(cards, act, what, digest=None):
    return cards.client.post(f"/api/held-acts/{act.id}/{what}", json={"digest": digest or act.digest})


def test_a_card_shows_the_act_whole(cards):
    act = _hold(cards.held)
    (card,) = cards.client.get("/api/held-acts").json()["acts"]
    assert (card["skill"], card["inputs"], card["code"], card["digest"]) == ("sends", INPUTS, act.code, act.digest)
    assert card["does"] == "Reaches outside this Mac" and card["before"] == "" and card["into"] == []
    _hold(cards.held, "joins", into=(Place("the desk lamp", "device:a"), SOMEWHERE))
    _hold(cards.held, "runs", scope="privileged_mutation")
    joins, runs = cards.client.get("/api/held-acts").json()["acts"][1:]
    assert joins["into"] == [{"called": "the desk lamp", "once": True}, {"called": SOMEWHERE.called, "once": False}]
    assert "change this Mac" in runs["does"]


def test_nobody_else_sees_one_or_answers_it(cards):
    act = _hold(cards.held)
    cards.owner = False
    assert cards.client.get("/api/held-acts").status_code == 403
    assert _post(cards, act, "approve").status_code == _post(cards, act, "deny").status_code == 403
    assert cards.asked == [] and cards.done == [] and cards.held.acts.waiting() == [act]


def test_confirmed_it_is_done_once_and_the_mac_shows_its_code(cards):
    act = _hold(cards.held)
    assert _post(cards, act, "approve").json() == {"confirmed": True, "stands": "doing"}
    assert len(cards.asked) == 1 and act.code in cards.asked[0] and "sends" in cards.asked[0]
    assert _post(cards, act, "approve").status_code == 409 and _post(cards, act, "deny").status_code == 409
    assert cards.done == [(act.id, INPUTS)] and len(cards.asked) == 1, "the Mac is not asked of one that does not wait"


def test_not_confirmed_nothing_is_done_and_it_still_waits(cards):
    act, cards.yes = _hold(cards.held), False
    assert _post(cards, act, "approve").json() == {"confirmed": False, "stands": "waits"}
    assert cards.done == [] and cards.held.acts.waiting() == [act]


@pytest.mark.parametrize("digest", ["0" * 64, "short", "Z" * 64])
def test_an_answer_for_any_other_act_is_not_one_for_this(cards, digest):
    act = _hold(cards.held)
    assert _post(cards, act, "approve", digest).status_code in {409, 422} and _post(cards, act, "deny", digest).status_code in {409, 422}
    assert cards.asked == [] and cards.held.acts.waiting() == [act]


def test_let_go_while_the_mac_asks_it_is_not_done(cards):
    act = _hold(cards.held)

    async def let_go():
        await cards.held.acts.deny(act.id, act.digest)

    cards.hold_up = let_go
    assert _post(cards, act, "approve").status_code == 409 and cards.done == []


def test_the_mac_asks_about_one_at_a_time(cards):
    act, other = _hold(cards.held), _hold(cards.held, params={"to": "the door"})
    named = cards.routes.Named(digest=other.digest)

    async def and_another():
        with pytest.raises(cards.routes.HTTPException) as refused:
            await cards.routes.approve(other.id, named, None)
        assert refused.value.status_code == 409 and "already asking" in refused.value.detail

    cards.hold_up = and_another
    assert _post(cards, act, "approve").json()["confirmed"] is True
    assert len(cards.asked) == 1 and cards.held.acts.waiting() == [other]


def test_denied_nothing_is_asked_of_the_mac(cards, monkeypatch):
    act, let_go = _hold(cards.held), []

    async def no(one):
        let_go.append(one.id)

    monkeypatch.setattr(doing, "he_said_no", no)
    assert _post(cards, act, "deny").json() == {"stands": "denied"}
    assert let_go == [act.id] and cards.asked == [] and cards.done == []


def test_nothing_but_the_card_takes_an_act_or_asks_the_mac():
    """No message, skill or work of hers has a way to. What does is found by name, wherever in her it is."""
    found = {"he_said_yes": set(), "the_owner_confirms": set(), "do_as_held": set(), "take": set()}
    for top in ("core", "interface", "skills"):
        for path in sorted((ROOT / top).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if not any(name in text for name in ("he_said_yes", "the_owner_confirms", "do_as_held", "acts_held")):
                continue
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Call):
                    called = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    if called in found and (called != "take" or "acts_held" in text):
                        found[called].add(str(path.relative_to(ROOT)))
    card = "interface/routes/held_acts.py"
    assert found == {"he_said_yes": {card}, "the_owner_confirms": {card}, "take": {card},
                     "do_as_held": {"core/understanding/doing_what_he_said_yes_to.py"}}


# ── what the card shows ─────────────────────────────────────────────────────

PAGE = ROOT / "interface" / "static"
#: As much of a page as a card is made with. What is put in one as text is never read as a page.
_DOC = """
const { AuraHeldActs: A } = (require(process.argv[1]), globalThis);
class Node {
  constructor(tag) { Object.assign(this, { tag, children: [], on: {}, attrs: {}, own: '', hidden: false, disabled: false }); }
  set textContent(text) { this.own = String(text); this.children = []; }
  get textContent() { return this.own + this.children.map(c => c.textContent).join('|'); }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  insertBefore(c, b) { c.parent = this; this.children.splice(this.children.indexOf(b), 0, c); return c; }
  remove() { this.parent.children = this.parent.children.filter(c => c !== this); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, f) { this.on[k] = f; }
  all(tag) { return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(c => c.all(tag))]; }
}
const doc = { createElement: tag => new Node(tag) };
const act = more => ({ id: 'a1', skill: 'sends', does: 'Reaches outside this Mac', what_for: 'what it is for', inputs: { to: 'the desk' },
                       code: 'AB12CD', digest: 'd'.repeat(64), stands: 'waits', before: '', ...more });
const out = (async () => { %s })();
out.then(x => console.log(JSON.stringify(x))).catch(e => { console.error(e); process.exit(1); });
"""


def _in_the_page(script: str):
    if shutil.which("node") is None:
        pytest.skip("node is needed to run the card")
    out = subprocess.run(["node", "-e", _DOC % script, str(PAGE / "held_acts.js")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout)


def test_what_cannot_be_seen_is_shown_by_its_number():
    hidden = {"\u202e": "202E", "\u200b": "200B", "\u2066": "2066", "\ufeff": "FEFF", "\u00ad": "00AD", "\u0000": "0000", "\u001b": "001B",
              "\u2028": "2028", "\u3164": "3164", "\u2800": "2800", "\ufe0f": "FE0F", "\U000e0041": "E0041", "\r": "000D"}
    shown = _in_the_page(f"return {json.dumps(list(hidden))}.map(c => A.seen('a' + c + 'b'));")
    assert shown == [f"a\\u{{{number}}}b" for number in hidden.values()]
    assert _in_the_page("return A.seen('two\\nlines\\tand é, 漢字, עברית');") == "two\nlines\tand é, 漢字, עברית"


def test_an_input_is_shown_whole_and_no_two_are_shown_alike():
    values = [5, "5", True, "true", None, "null", "", " ", "a\nb", "a\\nb", "a\\\nb", "a\\\\nb", "a\tb", "a\\tb", [], {}, ["a", "b"], "a, b",
              {"b": 1, "a": [2, {"c": "x" * 20000}]}, "\u202eevil", "\\u{202E}evil", "\\u202eevil", "\\\\u{202E}evil", "<img src=x onerror=alert(1)>"]
    shown = _in_the_page(f"return {json.dumps(values)}.map(A.shown);")
    assert len(set(shown)) == len(values), [one for one in shown if shown.count(one) > 1]
    assert "x" * 20000 in shown[next(i for i, one in enumerate(values) if isinstance(one, dict) and one)] and shown[-1] == '"<img src=x onerror=alert(1)>"'
    assert shown[values.index("a\nb")] == '"a\nb"' and shown[values.index("a\\nb")] == '"a\\\\nb"'


def test_a_card_is_made_of_text_and_never_of_what_it_says():
    made = _in_the_page("""const c = A.card(doc, act({ skill: '<b>sends\\u202e', inputs: { z: 1, '<i>a': '<script>x()</script>' } }), () => {});
      return { text: c.textContent, tags: [...new Set(c.all('pre').map(p => p.tag))], names: c.all('dt').map(d => d.textContent),
               values: c.all('pre').map(p => p.textContent), buttons: c.all('button').map(b => b.textContent) };""")
    assert "Use <b>sends\\u{202E}?" in made["text"] and "AB12CD" in made["text"] and "Reaches outside this Mac." in made["text"]
    assert made["names"] == ["<i>a", "z"] and made["values"] == ['"<script>x()</script>"', "1"]
    assert made["buttons"] == ["Don't do it", "Approve…"]
    script = (PAGE / "held_acts.js").read_text(encoding="utf-8")
    assert not any(one in script for one in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("))


@pytest.mark.parametrize(("before", "says"), [("unknown", "may already have happened"), ("done", "Approving does it again"), ("", ""), ("denied", "")])
def test_a_card_says_where_the_same_act_may_have_been_done(before, says):
    text = _in_the_page(f"return A.card(doc, act({{ before: {json.dumps(before)} }}), () => {{}}).textContent;")
    assert says in text and ("Approving" in text) == bool(says)


def test_a_card_says_where_it_would_go_and_whether_she_would_ask_again():
    text = _in_the_page("""return A.card(doc, act({ into: [{ called: 'the <b>lamp\\u202e', once: true }, { called: 'somewhere else', once: false }] }),
                           () => {}).all('p').map(p => p.textContent);""")
    assert "It would go into the <b>lamp\\u{202E}. Once you say yes, she won't ask about it again." in text
    assert "It would go into somewhere else." in text
    assert "It would go into" not in _in_the_page("return A.card(doc, act({}), () => {}).textContent;")


def test_an_answer_is_for_the_act_the_card_shows_and_says_what_became_of_it():
    got = _in_the_page("""const sent = []; let reply = { ok: true, json: async () => ({ confirmed: false }) };
      const held = new A.HeldActs(new Node('div'), { doc, headers: more => ({ ...more, mine: '1' }),
        fetch: async (url, how = {}) => { sent.push({ url, method: how.method, body: how.body, headers: how.headers }); return reply; } });
      held.show([act()]);
      const card = held.box.children[0], says = card.all('span').find(one => one.className === 'held-act-says'), [no, yes] = card.all('button'), seen = [];
      const press = async button => { const going = button.on.click(); seen.push([says.textContent, no.disabled]); await going; seen.push([says.textContent, no.disabled]); };
      await press(yes);
      reply = { ok: false, json: async () => ({ detail: 'The Mac is already asking.' }) }; await press(yes);
      reply = { ok: false, json: async () => { throw new Error('no'); } }; await press(yes);
      held.fetch = async () => { throw new Error('she is closed'); }; await press(yes);
      held.fetch = async (url, how) => { sent.push({ url, method: how.method, body: how.body }); return { ok: true, json: async () => ({ confirmed: true }) }; };
      await press(yes);
      return { sent, seen };""")
    assert got["sent"][0] == {"url": "/api/held-acts/a1/approve", "method": "POST", "body": json.dumps({"digest": "d" * 64}, separators=(",", ":")),
                              "headers": {"Content-Type": "application/json", "mine": "1"}}
    failed = "That didn't go through, so nothing was done."
    assert got["seen"] == [["Check your Mac for code AB12CD…", True], ["Not confirmed, so nothing was done.", False],
                           ["Check your Mac for code AB12CD…", True], ["The Mac is already asking.", False],
                           ["Check your Mac for code AB12CD…", True], [failed, False], ["Check your Mac for code AB12CD…", True], [failed, False],
                           ["Check your Mac for code AB12CD…", True], ["She's doing it now, and will tell you what comes of it.", True]]


def test_a_card_being_read_is_left_as_it_is_and_one_that_no_longer_waits_goes():
    got = _in_the_page("""const held = new A.HeldActs(new Node('div'), { doc, fetch: async () => ({ ok: false }) });
      held.show([act(), act({ id: 'a2' })]); const [first, second] = held.box.children;
      held.show([act({ inputs: { to: 'changed on the way' } }), act({ id: 'a2' })]);
      const same = held.box.children[0] === first && held.box.children[1] === second && first.textContent.includes('the desk');
      held.show([act({ digest: 'e'.repeat(64), inputs: { to: 'another act' } })]);
      const another = held.box.children.length === 1 && held.box.children[0] !== first && held.box.children[0].textContent.includes('another act');
      await held.look(); const kept = held.box.children.length; held.show([]);
      return [same, another, kept, held.box.children.length, held.box.hidden];""")
    assert got == [True, True, 1, 0, True]


def test_the_card_is_part_of_the_page_and_of_what_she_is_launched_with():
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    assert 'id="held-acts"' in page and page.index("/static/aura.js") < page.index("/static/held_acts.js")
    assert "interface/static/held_acts.js" in (ROOT / "core" / "runtime" / "launch_provenance.py").read_text(encoding="utf-8")
    from interface import server

    assert {"/api/held-acts", "/api/held-acts/{act_id}/approve", "/api/held-acts/{act_id}/deny"} <= {getattr(r, "path", "") for r in server.app.routes}
