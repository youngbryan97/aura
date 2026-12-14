"""Work of her own is one of the things she chooses, and holds back none of the rest.

LIVE 30 November 2026 a program of her own, cut off as she was closed, was taken up again when she was opened. It counted
as work somebody had asked for and it had no end, so for two hours none of 45 looks at what she could do came to an act.
Every request here is made up.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.agency import what_she_could_do as could
from core.runtime import work_somebody_asked_for
from core.understanding import carrying_out, workbench
from core.understanding.carrying_out import CameTo
from core.understanding.requests_of_her import (
    CUT_SHORT,
    HERSELF,
    LEFT_OFF,
    MET,
    PARTLY,
    PUT_DOWN,
    SET_ASIDE,
    Part,
    Request,
    RequestsOfHer,
    Try,
)
from core.understanding.workbench import Workbench, this_work
from interface.routes import her_own_time as route

pytestmark = pytest.mark.unit


@pytest.fixture
def works(monkeypatch, tmp_path):
    """Requests carried out for real, by what is stood in for what does each kind of thing."""
    from core.agency import her_own_time
    from core.understanding import project_lifecycle, requests_of_her

    made = SimpleNamespace(ledger=RequestsOfHer(tmp_path / "requests.json"), bench=Workbench(tmp_path / "bench.json"), counted=[], told=[], found=[],
                           best_kept=0, looks=0)

    async def nothing(*_how, **_more):
        return None

    async def builds(request, _tell):
        """Goes on until it is stopped, and looks whether it is as each ask of her model does."""
        made.counted.append(work_somebody_asked_for.under_way())
        try:
            while True:
                made.looks += 1
                await this_work().may_go_on()
                if made.looks >= made.ends:
                    return CameTo(how="built", parts=[Part("it runs", "met")])
                await asyncio.sleep(0.005)
        except workbench.PutDown:
            made.best_kept += 1
            raise

    made.ends = 10**9
    for where in (carrying_out, requests_of_her):
        monkeypatch.setattr(where, "get_requests_of_her", lambda: made.ledger)
    monkeypatch.setattr(project_lifecycle, "experiment_root", lambda: tmp_path / "experiments")
    monkeypatch.setattr(carrying_out, "get_workbench", lambda: made.bench)
    monkeypatch.setattr(carrying_out, "carriers", lambda: {"program": builds})
    monkeypatch.setattr(carrying_out, "_bench_kept", nothing)
    monkeypatch.setattr(her_own_time, "get_her_own_time", lambda: SimpleNamespace(finds=lambda *what: made.found.append(what)))
    monkeypatch.setattr(route, "CARRIED_S", 0.1)
    monkeypatch.setattr(route, "PUT_DOWN_S", 2.0)
    return made


def _asked(works, conversation=HERSELF, **how) -> Request:
    request = works.ledger.asked("Make a tide clock.", effect="program", conversation=conversation)
    request.experiment = conversation == HERSELF
    for name, value in how.items():
        setattr(request, name, value)
    return request


async def _let_go(request):
    task = carrying_out._UNDER_WAY.get(request.id)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# ── it ends with her time for it ────────────────────────────────────────────


def test_when_her_time_for_it_is_over_it_is_put_down_and_can_be_gone_on_with(works):
    request = _asked(works, parts=[Part("it runs", "unmet")])

    async def run():
        await route._make_her_own(request)
        return carrying_out.is_under_way(request)

    assert asyncio.run(run()) is False and works.best_kept == 1
    assert request.stands == CUT_SHORT and request.tries[-1].how == PUT_DOWN and works.found == [], "nothing is told of it yet"
    assert RequestsOfHer(works.ledger._path).get(request.id).stands == CUT_SHORT
    # It is among what she could do, beside making something new, and one of the things she chooses from.
    offered = could.things_to_make(route._make_her_own)
    assert f"make:{request.id}" in [option.id for option in offered]
    # Gone on with, it can be finished, and is told as what she found.
    works.ends = works.looks + 1
    asyncio.run(route._make_her_own(request))
    assert request.stands == MET and request.tries[-1].how == "built" and not works.found


def test_somebodys_is_not_put_down_when_her_time_for_it_is_over(works, monkeypatch):
    request = _asked(works, "c")

    async def run():
        await route._carry_on(request)
        looks = works.looks
        await asyncio.sleep(0.1)
        still = carrying_out.is_under_way(request) and works.looks > looks and not works.bench.get(request.id).stopped
        kept = works.best_kept
        await _let_go(request)
        return still, kept

    assert asyncio.run(run()) == (True, 0), "nothing has told it to stop, and it goes on"


def test_experiment_that_misses_its_yield_point_is_interrupted_and_can_resume(works, monkeypatch):
    async def never_looks(_request, _tell):
        await asyncio.sleep(30.0)

    monkeypatch.setattr(carrying_out, "carriers", lambda: {"program": never_looks})
    monkeypatch.setattr(route, "PUT_DOWN_S", 0.1)
    monkeypatch.setattr(route, "DRAIN_S", 0.2)
    request = _asked(works)

    async def run():
        await route._make_her_own(request)
        assert not carrying_out.is_under_way(request)

    asyncio.run(run())
    stored = RequestsOfHer(works.ledger._path).get(request.id)
    assert request.stands == stored.stands == CUT_SHORT
    assert request.tries[-1].how == stored.tries[-1].how == PUT_DOWN
    assert works.bench.get(request.id).state == "stopped"


def test_her_time_for_it_and_for_putting_it_down_are_within_what_an_act_is_given():
    import importlib

    from core.agency.her_own_time import AN_ACT_S

    fresh = importlib.import_module("interface.routes.her_own_time")
    assert min(fresh.PUT_DOWN_S, fresh.DRAIN_S) > 0
    assert fresh.CARRIED_S + fresh.PUT_DOWN_S + fresh.DRAIN_S < AN_ACT_S


@pytest.mark.parametrize(("says", "stands"), [
    (("put_down",), CUT_SHORT), (("stop",), SET_ASIDE),
    (("put_down", "stop"), SET_ASIDE),        # told to stop after she put it down, it is stopped
    (("stop", "put_down"), SET_ASIDE),        # and it stays stopped, whatever she does then
])
def test_what_she_puts_down_is_gone_on_with_and_what_somebody_stops_is_not(works, says, stands):
    request = _asked(works)

    async def run():
        assert carrying_out.put_down(request) is False, "there is nothing under way to put down"
        carrying_out.begin(request, tell=lambda _line: None, told=None)
        while not works.looks:
            await asyncio.sleep(0.005)
        work = works.bench.get(request.id)
        for one in says:
            getattr(work, one)() if one == "stop" else carrying_out.put_down(request)
        await carrying_out._UNDER_WAY[request.id]
        return work

    work = asyncio.run(run())
    assert request.stands == stands and work.state == "stopped" and works.best_kept == 1
    assert (request.tries[-1].how == PUT_DOWN) is (stands == CUT_SHORT)


def test_one_that_is_held_is_let_go_when_it_is_put_down(works):
    request = _asked(works)

    async def run():
        carrying_out.begin(request, tell=lambda _line: None, told=None)
        while not works.looks:
            await asyncio.sleep(0.005)
        works.bench.get(request.id).hold()
        await asyncio.sleep(0.03)
        carrying_out.put_down(request)
        await asyncio.wait_for(carrying_out._UNDER_WAY[request.id], 2.0)

    asyncio.run(run())
    assert request.stands == CUT_SHORT


# ── it holds nothing back, and is not taken up for her ──────────────────────


@pytest.mark.parametrize(("conversation", "counts"), [(HERSELF, False), ("c", True)])
def test_only_what_somebody_asked_for_counts_as_that(works, conversation, counts):
    works.ends = 1
    request = _asked(works, conversation)

    async def told(_request):
        return None

    async def run():
        carrying_out.begin(request, tell=lambda _line: None, told=told)
        await carrying_out._UNDER_WAY[request.id]

    asyncio.run(run())
    assert works.counted == [counts] and not work_somebody_asked_for.under_way()


#: A try that came to something, and so was told in the conversation; one cut short when she was closed, which was not.
_TOLD = Try(at=1.0, how="built", came_to="16 of 17 parts are so")
_CUT = Try(at=2.0, how=LEFT_OFF, came_to="cut short")


@pytest.mark.parametrize(("tries", "counts"), [([], True), ([_CUT], True), ([_TOLD], False), ([_TOLD, _CUT], False)])
def test_what_she_takes_up_herself_waits_on_nothing_once_they_were_told_what_it_came_to(works, tries, counts):
    """She chose to go on with something asked weeks before, and her preparing for what was asked that evening waited for it
    (LIVE 4 December 2026). Until they hear the first of what it comes to, they wait for it, and the rest of hers waits too."""
    works.ends = 1
    request = _asked(works, "c", tries=list(tries))

    async def run():
        await route._carry_on(request)
        await asyncio.gather(*carrying_out._UNDER_WAY.values())

    asyncio.run(run())
    assert works.counted == [counts] and request.stands == MET and not work_somebody_asked_for.under_way()


@pytest.mark.asyncio
@pytest.mark.parametrize("kept_result", [False, True])
async def test_resumed_anchored_work_priority_depends_on_its_saved_result(works, monkeypatch, tmp_path, kept_result):
    from hashlib import sha256

    from core.container import ServiceContainer
    from core.conversation.persistence import ConversationPersistence
    from core.runtime.work_somebody_asked_for import WORK_ORIGIN
    from core.understanding.requests_of_her import WorkChatAnchor

    works.ends = 1
    session = "owner-studio"
    request = _asked(works, session, tries=[_TOLD])
    principal = "owner"
    digest = sha256(principal.encode()).hexdigest()
    request.chat_anchor = WorkChatAnchor(session, digest, "original")
    store = ConversationPersistence(tmp_path / "chat.db")
    store.record_exchange(
        request.said, "Queued in Work.", session_id=session, cid="original", principal_id=principal,
        principal_surface="owner", exchange_metadata={"work_subject_id": request.id},
    )
    store.record_turn(
        "aura", "Which clock face would you like?", WORK_ORIGIN, f"original:after:{'1' * 32}", session,
        metadata={"work_subject_id": request.id, "unasked": True},
    )
    if kept_result:
        assert store.record_work_notice(
            session_id=session, exchange_id="original", principal_digest=digest, work_id=request.id,
            occurrence_id="2" * 32, text="The tide clock is ready.",
        )
    # Reopen the database to exercise priority from the durable record alone.
    reopened = ConversationPersistence(tmp_path / "chat.db")
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: reopened if name == "persistence" else default,
    ))
    await route._carry_on(request)
    await asyncio.gather(*carrying_out._UNDER_WAY.values())
    assert works.counted == [not kept_result]
    assert request.stands == MET


@pytest.mark.parametrize(("tries", "counts"), [([_CUT], True), ([_TOLD, _CUT], False)])
def test_what_is_taken_up_when_she_is_opened_waits_on_nothing_once_they_were_told_what_it_came_to(works, tries, counts):
    works.ends = 1
    request = _asked(works, "c", stands=CUT_SHORT, tries=list(tries))

    async def told(_request):
        return None

    async def run():
        taken = await carrying_out.take_up_what_was_left(tell=lambda _line: None, told=told, ledger=works.ledger, waits_s=0.01)
        await asyncio.gather(*carrying_out._UNDER_WAY.values())
        return taken

    assert asyncio.run(run()) == [request] and works.counted == [counts] and request.stands == MET


@pytest.mark.asyncio
async def test_only_an_exact_sealed_work_admission_survives_the_start_gap(works, tmp_path):
    from core.runtime.chat_delivery_journal import ChatDeliveryJournal, DeliveryIdentity, DeliveryState
    from core.understanding.requests_of_her import WorkAdmission

    works.ends = 1
    journal = ChatDeliveryJournal(tmp_path / "chat.sqlite3")
    no_start = []
    for kind in ("sealed", "unsealed", "different_work", "different_generation", "changed_inputs", "held"):
        request = _asked(works, "studio")
        identity = DeliveryIdentity.create(principal="owner", session_id="studio", idempotency_key=kind)
        admitted = await journal.reserve(identity, "a" * 64)
        record = admitted.record
        request.chat_admission = WorkAdmission(
            identity, record.turn_id, record.generation, request.admission_basis(),
        )
        if kind != "unsealed":
            await journal.finalize(admitted, state=DeliveryState.COMPLETED, http_status=200, response={
                "response": "Queued in Work.",
                "status": "work_admitted",
                "turn_id": record.turn_id,
                "idempotency_key": identity.idempotency_key,
                "delivery_state": "completed",
                "delivery_generation": record.generation + (kind == "different_generation"),
                "work_admission": request.chat_admission.marker("unrelated" if kind == "different_work" else request.id),
                "history_exchange_id": "owner-exchange",
            })
        if kind == "changed_inputs":
            request.added.append("Use a different design.")
        if kind == "held":
            request.user_held = True
        if kind == "sealed":
            expected_id = request.id
        else:
            no_start.append(request.id)
    await works.ledger.keep()
    works.ledger = RequestsOfHer(works.ledger._where())
    fresh_journal = ChatDeliveryJournal(journal.db_path)
    reports = []

    async def told(request):
        reports.append(request.id)

    async def recover():
        taken = await carrying_out.take_up_what_was_left(
            tell=lambda _line: None, told=told, ledger=works.ledger, read_delivery=fresh_journal.get,
        )
        await asyncio.gather(*carrying_out._UNDER_WAY.values())
        return taken

    (started,) = await recover()
    assert started.id == expected_id and started.stands == MET and started.told == "Queued in Work."
    assert started.chat_admission is None
    restored = RequestsOfHer(works.ledger._where()).get(started.id)
    assert restored.chat_anchor is not None and restored.chat_anchor.exchange_id == "owner-exchange"
    assert all(works.ledger.get(request_id).stands == "open" for request_id in no_start)
    assert await recover() == [] and reports == [expected_id] and works.looks == 1


@pytest.mark.asyncio
async def test_owner_chat_admits_work_and_runs_it_without_waiting_on_the_response_socket(works, monkeypatch, tmp_path):
    import json
    from unittest.mock import AsyncMock

    from starlette.requests import Request as HttpRequest

    from core.ethics.conscience import Verdict
    from core.runtime.chat_delivery_journal import ChatDeliveryJournal
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_carrying_out, chat_delivery

    works.ends = 1
    journal = ChatDeliveryJournal(tmp_path / "chat.sqlite3")
    monkeypatch.setattr(chat_delivery, "get_chat_delivery_journal", lambda: journal)
    monkeypatch.setattr(chat_carrying_out, "get_requests_of_her", lambda: works.ledger)
    monkeypatch.setattr(chat_carrying_out, "get_workbench", lambda: works.bench)
    monkeypatch.setattr(chat_carrying_out, "tell_what_it_came_to", AsyncMock())
    monkeypatch.setattr("interface.auth.local_owner_principal_id", lambda: "work-probe-owner")
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def read(said, **_):
        asked = Asked(said=said, effect="program", decision="act", asking=0.9, sure=0.9,
                      by_effect={"program": 0.9, "talk": 0.1})
        hold(asked)
        return asked

    monkeypatch.setattr(chat, "read_what_this_turn_asks", read)
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", AsyncMock(
        side_effect=AssertionError("a work acknowledgement does not need language generation"),
    ))
    body = chat.ChatRequest(message="Build me a tide clock.", session_id="work-admission-studio")
    request = HttpRequest({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [
            (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
            (b"x-aura-surface", b"desktop-ui"), (b"x-idempotency-key", b"admission-tide-clock"),
        ],
    })
    response = await chat.api_chat(body, request, None, None)
    payload = json.loads(response.body)
    assert response.status_code == 200 and payload["status"] == "work_admitted", payload
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    work_id = payload["work_admission"]["request_id"]
    task = carrying_out._UNDER_WAY.get(work_id)
    if task is not None:
        await asyncio.wait_for(task, timeout=3)
    held = works.ledger.get(work_id)
    assert held.stands == MET and held.chat_admission is None and works.looks == 1
    assert held.chat_anchor is not None
    assert held.chat_anchor.exchange_id == payload["history_exchange_id"]
    assert held.chat_anchor.belongs_to("work-probe-owner")
    chat_carrying_out.tell_what_it_came_to.assert_awaited_once_with(held)
    replay = await chat.api_chat(body, request, None, None)
    assert json.loads(replay.body)["turn_id"] == payload["turn_id"] and works.looks == 1


@pytest.mark.parametrize("tries", [[], [_TOLD], [_TOLD, _CUT]])
def test_what_they_begin_is_waited_for_however_often_they_were_told_of_it(works, tries):
    """Asked again, or told to go on with it, it is theirs and waited for now."""
    works.ends = 1
    request = _asked(works, "c", tries=list(tries))

    async def told(_request):
        return None

    async def run():
        carrying_out.begin(request, tell=lambda _line: None, told=told)
        await carrying_out._UNDER_WAY[request.id]

    asyncio.run(run())
    assert works.counted == [True]


def test_what_was_her_own_is_not_taken_up_for_her_when_she_is_opened(works):
    hers = _asked(works, stands=CUT_SHORT, tries=[Try(at=1.0, how=LEFT_OFF)])
    theirs = _asked(works, "c", stands=CUT_SHORT, tries=[Try(at=1.0, how=LEFT_OFF)])
    works.ends = 1

    async def told(_request):
        return None

    async def run():
        taken = await carrying_out.take_up_what_was_left(tell=lambda _line: None, told=told, ledger=works.ledger, waits_s=0.01)
        await asyncio.gather(*carrying_out._UNDER_WAY.values())
        return taken

    assert asyncio.run(run()) == [theirs] and theirs.stands == MET and hers.stands == CUT_SHORT
    assert f"make:{hers.id}" in [option.id for option in could.things_to_make(route._make_her_own)]


@pytest.mark.asyncio
async def test_an_active_private_experiment_does_not_block_recovering_owner_work(works):
    private = _asked(works)
    owner = _asked(works, "c", stands=CUT_SHORT, tries=[Try(at=1.0, how=LEFT_OFF)])
    private_started = asyncio.Event()
    told = asyncio.Event()

    async def private_carrier(_request, _tell):
        private_started.set()
        await asyncio.Future()

    async def owner_carrier(_request, _tell):
        assert carrying_out.is_under_way(private) and work_somebody_asked_for.under_way()
        return CameTo(how="built", parts=[Part("it runs", MET)])

    async def note(request):
        assert request is owner
        told.set()

    assert carrying_out.begin(private, tell=lambda _: None, told=note, carrier=private_carrier)
    try:
        await asyncio.wait_for(private_started.wait(), 1.0)
        from unittest.mock import patch

        with patch.object(carrying_out, "carriers", return_value={"program": owner_carrier}):
            resumed = await asyncio.wait_for(carrying_out.take_up_what_was_left(
                tell=lambda _: None, told=note, ledger=works.ledger, waits_s=0.01,
            ), 1.0)
        await asyncio.wait_for(told.wait(), 1.0)
        assert resumed == [owner] and owner.stands == MET
    finally:
        await _let_go(private)


# ── what came of it ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(("stands", "how", "stopped"), [
    (CUT_SHORT, PUT_DOWN, False), (CUT_SHORT, LEFT_OFF, True), (CUT_SHORT, "it was stopped", True), (CUT_SHORT, "", True),
    (SET_ASIDE, PUT_DOWN, True), (SET_ASIDE, "it was stopped by them", True), (PARTLY, "built", False), (MET, "built", False),
])
def test_what_she_put_down_herself_has_come_to_what_there_is_of_it(works, stands, how, stopped):
    """What ends for another reason has come to nothing yet, and nothing is learned from it."""
    async def make(request):
        request.parts = [Part("one", "met"), Part("two", "unmet")]
        request.stands, request.tries = stands, [Try(at=1.0, how=how)] if how else []

    for does in (lambda: could._made(_asked(works), make, began=True), lambda: could._did(_asked(works), make)):
        came = asyncio.run(does())
        assert came.put_down is stopped and (stopped or came.got == 0.5)


def test_experiment_yields_when_a_foreground_turn_arrives(works, monkeypatch):
    from core.runtime import foreground_guard

    request = _asked(works)
    monkeypatch.setattr(route, "CARRIED_S", 12.0)
    monkeypatch.setattr(foreground_guard, "foreground_activity_reason",
                        lambda: "foreground_chat_active" if works.looks else "")

    async def run():
        await route._make_her_own(request)

    asyncio.run(run())
    assert request.stands == CUT_SHORT and request.tries[-1].how == PUT_DOWN
