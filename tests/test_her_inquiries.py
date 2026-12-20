"""An own-time inquiry keeps readings and only credits an independent result."""
from __future__ import annotations

import asyncio

import pytest

from core.agency.her_inquiries import (
    LET_GO_AFTER,
    AnswerEvidence,
    Inquiry,
    InquiryResource,
    NotNowError,
    Page,
    Question,
    Reading,
    investigate_one,
    look_into_one,
)
from core.agency.her_own_time import HerOwnTime
from core.agency.what_she_does_next import WhatSheDoesNext

QUESTION = "Where does a limpet go at low tide?"
HOMING = Page("https://a.example/limpets", "Limpets", "Each limpet returns to its own scar on the rock before low tide.")
PRICES = Page("https://b.example/prices", "Seafood prices", "Limpets sell for nine euros a kilo.")
CHECKED = AnswerEvidence(QUESTION, "Back to its own scar.", (Reading(HOMING.url, "material-digest", HOMING.text),))


def _of(*given):
    opened = []

    async def pages(words):
        async def read(page):
            opened.append((words, page.url if page else ""))
            return page

        return [lambda page=page: read(page) for page in given]

    return pages, opened


def _pass(inquiry, pages, proof=None):
    async def resolve(question):
        return proof

    seen = []
    return asyncio.run(look_into_one(inquiry, resolve=resolve, pages=pages, seen=seen.extend)), seen


def test_reading_related_or_unrelated_passages_does_not_close_a_question():
    inquiry = Inquiry(QUESTION)
    pages, opened = _of(PRICES, HOMING)

    one, seen = _pass(inquiry, pages)

    assert one.got == 0.0 and not inquiry.is_done
    assert opened == [(QUESTION, PRICES.url), (QUESTION, HOMING.url)]
    assert seen == [PRICES.url, HOMING.url]
    assert set(one.question.readings) == {PRICES.url, HOMING.url}
    assert all(one.question.readings.values())
    assert inquiry.known() == []


def test_checked_answer_keeps_the_deciding_evidence_and_needs_no_new_fetch():
    inquiry = Inquiry(QUESTION)
    pages, opened = _of(HOMING)

    one, seen = _pass(inquiry, pages, CHECKED)

    assert one.got == 1.0 and inquiry.is_done
    assert one.question.where == HOMING.url
    assert seen == opened == []
    assert inquiry.known() == [f"{QUESTION} {CHECKED.answer}"]
    restored = Inquiry.of(inquiry.kept())
    assert restored.is_done
    assert restored.questions[0].evidence == CHECKED


def test_a_result_for_a_different_question_cannot_close_this_one():
    inquiry = Inquiry("How long does a limpet live?")

    one, _ = _pass(inquiry, _of(HOMING)[0], CHECKED)

    assert one.got == 0.0 and not inquiry.is_done


def test_legacy_model_selected_questions_are_kept_without_completion_credit():
    old = {"about": QUESTION, "questions": [{"question": "What is the price?", "search": "limpet prices",
                                            "stands": "answered", "answer": "Nine euros.", "where": PRICES.url}]}
    inquiry = Inquiry.of(old)

    assert inquiry.previous_questions == old["questions"]
    assert not inquiry.is_done and inquiry.met == 0.0 and not inquiry.known()
    one, _ = _pass(inquiry, _of()[0], CHECKED)
    assert one.question.question == QUESTION and inquiry.is_done


def test_stale_evidence_reopens_the_exact_question():
    stale = AnswerEvidence(QUESTION, CHECKED.answer, CHECKED.readings, "2000-01-01")
    inquiry = Inquiry(QUESTION, [Question(QUESTION, QUESTION, "answered", tries=LET_GO_AFTER, evidence=stale)])

    assert not inquiry.is_done and inquiry.next() is inquiry.questions[0]
    one, _ = _pass(inquiry, _of(HOMING)[0])
    assert one.question.tries == 1 and one.question.stands == "open" and not inquiry.is_done


def test_unreadable_pages_do_not_consume_an_attempt():
    inquiry = Inquiry(QUESTION)

    with pytest.raises(NotNowError):
        _pass(inquiry, _of(None)[0])
    assert inquiry.next().tries == 0

    for _ in range(LET_GO_AFTER):
        _pass(inquiry, _of(None, HOMING)[0])
    assert inquiry.next() is None and not inquiry.is_done


@pytest.mark.asyncio
async def test_investigation_changes_resources_with_one_goal_and_checks_new_material():
    actions = []

    async def unresolved(_question):
        return None

    async def unavailable(query):
        actions.append(("first", query))
        raise NotNowError("busy")

    async def observed(query):
        actions.append(("second", query))
        return (HOMING,)

    async def assess(question, material):
        assert question == QUESTION
        return CHECKED if material[0].url == HOMING.url else None

    resources = [InquiryResource("an observed endpoint", unavailable, 1.0), InquiryResource("a publication", observed, 1.0)]
    inquiry = Inquiry(QUESTION)
    first = await investigate_one(inquiry, resolve=unresolved, assess=assess, resources=resources, seen=lambda _: None)
    assert first.waiting and first.got == 0
    resumed = Inquiry.of(inquiry.kept())
    second = await investigate_one(resumed, resolve=unresolved, assess=assess, resources=resources, seen=lambda _: None)
    assert second.got == 1 and resumed.is_done and first.question.question == second.question.question
    assert actions == [("first", QUESTION), ("second", QUESTION)]



@pytest.mark.asyncio
async def test_an_interrupted_check_resumes_from_the_observation_checkpoint(tmp_path, monkeypatch):
    import json

    from core.rebuilding import her_build_writes

    def write(operation, path, *args, **_context):
        if operation == "write_text":
            path.write_text(args[0], encoding="utf-8")

    monkeypatch.setattr(her_build_writes, "governed", write)
    journal = tmp_path / "own-time.json"
    hers = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), journal)
    monkeypatch.setattr(hers.chooser, "keep", lambda: None)
    inquiry = hers.inquiry("want:limpets", QUESTION)
    checking = asyncio.Event()
    reads = []

    async def unresolved(_question):
        return None

    async def observe(question):
        reads.append(question)
        return [HOMING]

    async def interrupted_check(_question, _pages):
        checking.set()
        await asyncio.Future()

    resources = [InquiryResource("publication", observe, 1.0)]
    working = asyncio.create_task(investigate_one(
        inquiry, resolve=unresolved, assess=interrupted_check, resources=resources, seen=hers.is_new,
        checkpoint=hers.keep,
    ))
    await asyncio.wait_for(checking.wait(), timeout=5.0)
    working.cancel()
    with pytest.raises(asyncio.CancelledError):
        await working
    assert json.loads(journal.read_text())["inquiries"]["want:limpets"]["questions"][0]["stands"] == "partly"

    restored = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), journal)
    assert await restored.restore()

    async def assess(question, pages):
        assert question == QUESTION and [page.url for page in pages] == [HOMING.url]
        return CHECKED

    answered = await investigate_one(
        restored.inquiry("want:limpets", QUESTION), resolve=unresolved, assess=assess, resources=resources,
        seen=restored.is_new,
    )
    assert answered.got == 1.0 and reads == [QUESTION]



@pytest.mark.asyncio
async def test_a_slow_material_check_does_not_hold_the_other_sources_or_retry_forever():
    calls = []
    checks = []

    async def unresolved(_question):
        return None

    async def check(_question, pages):
        checks.append(tuple(page.url for page in pages))
        await asyncio.Future()

    async def publication(_question):
        calls.append("publication")
        return [HOMING]

    async def independent(_question):
        calls.append("independent")
        return []

    resources = [InquiryResource("publication", publication, 1.0), InquiryResource("independent", independent, 1.0)]
    inquiry = Inquiry(QUESTION)

    async def advance():
        return await investigate_one(inquiry, resolve=unresolved, assess=check, resources=resources,
                                     seen=lambda _: None, verify_within_s=0.03)

    assert (await advance()).waiting
    inquiry = Inquiry.of(inquiry.kept())
    final = await advance()
    assert not final.waiting and final.got == 0
    assert not inquiry.can_continue and not inquiry.is_done
    [retained] = inquiry.questions[0].material
    assert (retained.url, retained.text) == (HOMING.url, HOMING.text) and retained.material_digest
    assert await advance() is None
    assert calls == ["publication", "independent"]
    assert checks == [(HOMING.url,), (HOMING.url,)]


@pytest.mark.asyncio
async def test_a_deferred_pure_check_stays_open_with_a_bounded_retry():
    async def deferred(_question):
        raise NotNowError("worker busy")

    inquiry = Inquiry(QUESTION)
    for waiting in (True, False):
        result = await investigate_one(inquiry, resolve=deferred, resources=(), seen=lambda _: None)
        assert result.waiting is waiting and result.got == 0
        inquiry = Inquiry.of(inquiry.kept())
    assert not inquiry.can_continue and not inquiry.is_done


@pytest.mark.asyncio
async def test_only_one_task_reads_an_inquiry_and_its_checked_result_survives_restart(tmp_path, monkeypatch):
    from core.agency import what_she_could_do
    from core.rebuilding import her_build_writes

    def write(operation, path, *args, **_context):
        if operation == "write_text":
            path.write_text(args[0], encoding="utf-8")

    monkeypatch.setattr(her_build_writes, "governed", write)
    journal = tmp_path / "own-time.json"
    chooser = WhatSheDoesNext(tmp_path / "chooser.json")
    monkeypatch.setattr(chooser, "keep", lambda: None)
    hers = HerOwnTime(chooser, journal)
    reading, release = asyncio.Event(), asyncio.Event()

    async def resolve(question):
        assert question == QUESTION
        reading.set()
        await release.wait()
        return CHECKED

    async def look(inquiry, seen):
        return await investigate_one(inquiry, resolve=resolve, resources=(), seen=seen)

    key = "goal:limpets"
    first = asyncio.create_task(what_she_could_do._look_into(hers, look, key, QUESTION))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5.0)
        pending, _ = await what_she_could_do._look_into(hers, look, key, QUESTION)
        assert pending.put_down and not pending.evidence
    finally:
        release.set()
    completed, _ = await first
    assert completed.got == 1.0 and completed.evidence == (HOMING.url,)

    async def no_repeat(_inquiry, _seen):
        pytest.fail("the verified answer was unnecessarily recomputed")

    restarted = HerOwnTime(chooser, journal)
    remembered, _ = await what_she_could_do._look_into(restarted, no_repeat, key, QUESTION)
    # Retained, it is complete and earns no new progress (bdacabf32): what was found the first time is not found again.
    assert remembered.got == 0.0 and remembered.declined and remembered.checked_complete
    assert remembered.evidence == completed.evidence
    assert len(restarted.found) == 1


@pytest.mark.asyncio
async def test_distinct_sources_can_make_progress_without_an_answer_or_a_repeat():
    fired = []

    async def unresolved(_question):
        return None

    def source(name, page):
        async def read(question):
            fired.append((name, question))
            return (page,)
        return InquiryResource(name, read, 1.0)

    resources = [source("one", PRICES), source("another", PRICES)]
    inquiry = Inquiry(QUESTION)
    first = await investigate_one(inquiry, resolve=unresolved, resources=resources, seen=lambda _: None)
    second = await investigate_one(inquiry, resolve=unresolved, resources=resources, seen=lambda _: None)
    assert first.advanced and first.got == 0
    assert not second.advanced and second.got == 0
    assert await investigate_one(inquiry, resolve=unresolved, resources=resources, seen=lambda _: None) is None
    assert not inquiry.is_done and inquiry.known() == []
    assert fired == [("one", QUESTION), ("another", QUESTION)]


def test_live_own_time_wires_exact_computation_without_source_search(monkeypatch, tmp_path):
    from core.epistemics import what_she_has_verified
    from interface.routes import her_own_time as route

    async def no_search(_query):
        raise AssertionError("an exact computation needs no search")

    monkeypatch.setattr(route, "_pages", no_search)
    monkeypatch.setattr(what_she_has_verified, "_STORE", what_she_has_verified.VerifiedFacts(tmp_path / "verified.json"))
    inquiry = Inquiry("17 * 23 + 4 = 365")
    one = asyncio.run(route._looks(inquiry, lambda _pages: None))

    assert one.got == 1.0 and inquiry.is_done
    assert "does not hold" in one.question.answer and "395" in one.question.answer
    assert one.question.evidence.readings[0].address == "program:arithmetic"


def test_retained_arithmetic_must_support_the_visible_answer_and_verdict(monkeypatch, tmp_path):
    from core.epistemics import what_she_has_verified as verified
    from interface.routes import her_own_time as route

    monkeypatch.setattr(verified, "_STORE", verified.VerifiedFacts(tmp_path / "verified.json"))
    inquiry = Inquiry("17 * 23 + 4 = 365")
    asyncio.run(route._looks(inquiry, lambda _pages: None))
    kept = inquiry.kept()
    assert Inquiry.of(kept).is_done

    stored = kept["questions"][0]
    stored.update(answer="A stale displayed answer", where="a stale source")
    [visible] = route._current_inquiry_view(Inquiry.of(kept))["questions"]
    assert "does not hold" in visible["answer"] and visible["where"] == "program:arithmetic"

    evidence = stored["evidence"]
    for key, changed in (("answer", "The equality holds."), ("claim_value", "holds")):
        previous = evidence[key]
        evidence[key] = changed
        assert not Inquiry.of(kept).is_done
        evidence[key] = previous
    evidence["question"] = stored["question"] = "17 * 23 + 4 = 395"
    assert not Inquiry.of(kept).is_done


@pytest.mark.asyncio
async def test_own_time_retains_a_checked_equation_before_considering_sources(monkeypatch):
    from interface.routes import her_own_time as route

    async def forbid(*_args, **_kwargs):
        pytest.fail("A complete equation does not require a source lookup.")

    monkeypatch.setattr(route, "_pages", forbid)
    monkeypatch.setattr("core.cognition.asking_her_sources.read_local_source", forbid)
    question = "Solve (length^2 - 1)/(length - 1) = 0."
    inquiry = Inquiry(question)
    result = await route._looks(inquiry, lambda _pages: None)
    assert result.got == 1.0 and result.question.evidence.candidate == "[-1]"
    assert Inquiry.of(inquiry.kept()).is_done


def test_live_own_time_retains_the_independent_sources_for_the_exact_claim(monkeypatch, tmp_path):
    from core.epistemics import what_she_has_verified as verified
    from interface.routes import her_own_time as route

    claim = "The first Earth satellite was Sputnik 1."
    store = verified.VerifiedFacts(tmp_path / "verified.json")
    a, b = "https://nasa.gov/sputnik", "https://www.britannica.com/topic/Sputnik"
    monkeypatch.setattr(verified, "_STORE", store)
    store.attest(claim, a, verified.SUPPORTED, "Sputnik 1 was the first Earth satellite.", source_digest="a")
    assert route._checked_answer(claim) is None
    store.attest(claim, b, verified.SUPPORTED, "The first artificial satellite, Sputnik 1.", source_digest="b")

    receipt = route._checked_answer(claim)
    assert receipt is not None
    assert {r.address for r in receipt.readings} == {a, b}
    assert route._checked_answer(claim.removesuffix(".") + "?") is None


@pytest.mark.asyncio
async def test_own_time_rechecks_a_claim_using_pages_it_actually_opened(monkeypatch, tmp_path):
    import time
    from types import SimpleNamespace

    from core.cognition import asking_her_sources

    from core.epistemics import what_she_has_verified as verified
    from interface.routes import her_own_time as route

    claim = "The first artificial satellite was Sputnik 1."
    monkeypatch.setattr(verified, "_STORE", verified.VerifiedFacts(tmp_path / "verified.json"))
    today = time.strftime("%Y-%m-%d")
    pages = [Page("https://www.nasa.gov/sputnik", "NASA", claim, read_at=today),
             Page("https://www.britannica.com/topic/Sputnik", "Britannica", claim + " It was launched in 1957.", read_at=today)]

    attempted = []

    async def local(query, source):
        assert query == claim
        attempted.append(source)
        return SimpleNamespace(completed=True, told=())

    async def fetch(query):
        assert query == claim
        attempted.append(asking_her_sources.WEB)

        async def read(page):
            return page

        return [lambda page=page: read(page) for page in pages]

    monkeypatch.setattr(route, "_pages", fetch)
    monkeypatch.setattr(asking_her_sources, "read_local_source", local)
    inquiry = Inquiry(claim)
    for source in (asking_her_sources.LIBRARY, asking_her_sources.MEMORY):
        reading = await route._looks(inquiry, lambda _: None)
        assert reading.resource == source and not inquiry.is_done
    one = await route._looks(inquiry, lambda _: None)
    assert one.got == 1.0 and inquiry.is_done
    assert attempted == [asking_her_sources.LIBRARY, asking_her_sources.MEMORY, asking_her_sources.WEB]
    assert {reading.address for reading in one.question.evidence.readings} == {page.url for page in pages}
    assert Inquiry.of(inquiry.kept()).is_done


def test_what_she_is_finding_out_is_kept_when_she_is_closed(tmp_path, monkeypatch):
    from pathlib import Path

    from core.rebuilding import her_build_writes

    monkeypatch.setattr(her_build_writes, "governed", lambda what, path, *args, **_how: Path(path).write_text(args[0], encoding="utf-8") if what == "write_text" else None)
    hers = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), tmp_path / "hers.json")
    monkeypatch.setattr(hers.chooser, "keep", lambda: None)
    inquiry = hers.inquiry("want:limpets", "limpets")
    inquiry.questions.append(Question(QUESTION, "limpet homing", "answered", CHECKED.answer,
                                       HOMING.text, HOMING.url, 1, evidence=CHECKED))
    asyncio.run(hers.keep())
    again = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), tmp_path / "hers.json")
    again._load()
    assert again.inquiry("want:limpets", "limpets").questions == inquiry.questions
    assert again.inquiry("want:limpets", "limpets in winter").questions == [], "another thing to find out is begun from nothing"



@pytest.mark.asyncio
async def test_a_cancelled_writer_cannot_overwrite_the_next_revision(tmp_path, monkeypatch):
    import json
    from threading import Event

    from core.rebuilding import her_build_writes

    entered, clear = Event(), Event()
    revisions = []

    def write(operation, path, *args, **_context):
        if operation != "write_text":
            return
        revision = json.loads(args[0])["before"]["what"]
        revisions.append(revision)
        if revision == "first":
            entered.set()
            assert clear.wait(timeout=5)
        path.write_text(args[0], encoding="utf-8")

    monkeypatch.setattr(her_build_writes, "governed", write)
    journal = tmp_path / "own-time.json"
    hers = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), journal)
    monkeypatch.setattr(hers.chooser, "keep", lambda: None)
    hers.before = {"what": "first"}
    older = asyncio.create_task(hers.keep())
    assert await asyncio.to_thread(entered.wait, 5)
    older.cancel()
    hers.before = {"what": "second"}
    newer = asyncio.create_task(hers.keep())
    try:
        await asyncio.sleep(0)
        assert revisions == ["first"]
    finally:
        clear.set()
    with pytest.raises(asyncio.CancelledError):
        await older
    await newer
    assert revisions == ["first", "second"]
    assert json.loads(journal.read_text())["before"] == {"what": "second"}


@pytest.mark.asyncio
async def test_the_own_time_view_restores_the_journal_before_any_action(tmp_path, monkeypatch):
    import json

    from core.agency import her_own_time
    from interface.routes import her_own_time as route

    journal = tmp_path / "own-time.json"
    original = {"inquiries": {"want:limpets": Inquiry(QUESTION, [Question(QUESTION, QUESTION)]).kept()}}
    journal.write_text(json.dumps(original), encoding="utf-8")
    hers = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), journal)
    monkeypatch.setattr(her_own_time, "get_her_own_time", lambda: hers)

    first, second = await asyncio.gather(route.her_own_time(), route.her_own_time())
    assert json.loads(first.body)["finding_out"] == json.loads(second.body)["finding_out"]
    assert json.loads(first.body)["finding_out"][0]["questions"][0]["question"] == QUESTION
    assert json.loads(journal.read_bytes()) == original

    journal.write_text("{", encoding="utf-8")
    missing = HerOwnTime(WhatSheDoesNext(tmp_path / "chooser.json"), journal)
    monkeypatch.setattr(her_own_time, "get_her_own_time", lambda: missing)
    assert (await route.her_own_time()).status_code == 503
    await missing.keep()
    assert journal.read_text() == "{"


def test_the_inquiries_kept_are_the_ones_last_worked_on(tmp_path, monkeypatch):
    from core.agency import her_own_time

    monkeypatch.setattr(her_own_time, "KEPT", 3)
    hers = HerOwnTime(WhatSheDoesNext(tmp_path / "c.json"), tmp_path / "h.json")
    for n in range(5):
        hers.inquiry(f"want:{n}", str(n)).changed_at = float(n + 1)
    assert set(hers.inquiries) == {"want:2", "want:3", "want:4"}


@pytest.mark.parametrize("replace_corpus", [False, True])
def test_what_her_search_answered_from_her_library_is_read_from_her_library(monkeypatch, tmp_path, replace_corpus):
    """A search result still names the same material when its page is opened."""
    import core.knowledge.local_corpus as corpus
    from core.skills.local_reference import LocalReferenceSearchSkill
    from interface.routes import her_own_time as route

    title = "Noise regulation"
    store = corpus.LocalCorpusStore(tmp_path / "test-corpus.db")
    store.add_documents([(title, "Many towns set quiet hours from 10 pm to 7 am.", "wikipedia")])
    replacement = corpus.LocalCorpusStore(tmp_path / "replacement.db")
    replacement.add_documents([(title, "Many towns set quiet hours from 6 pm to 8 am.", "wikipedia")])
    current = store

    async def searched(words):
        result = await LocalReferenceSearchSkill().execute({"query": words}, {})
        result["results"].append({"title": "Elsewhere", "source": "web", "url": "https://example.org/quiet"})
        return dict(result, ok=True)

    monkeypatch.setattr(route, "_search", searched)
    monkeypatch.setattr(corpus, "get_local_corpus_store", lambda: current)

    async def read_them():
        nonlocal current
        pages = await route._pages("quiet hours")
        assert len(pages) == 2
        if replace_corpus:
            current = replacement
        return await pages[-1]()

    page = asyncio.run(read_them())
    if replace_corpus:
        assert page is None
    else:
        assert page.url == "her library, document 1"
        assert page.title == title and "10 pm to 7 am" in page.text
        assert not page.read_at


def test_her_search_on_her_own_time_goes_through_her_capability_engine(monkeypatch):
    """What she searches for on her own time is asked of her capability engine, where her will decides on it. The
    governance sweep found it reached through the old shim on 27 November 2026."""
    import core.capability_engine as capability_engine
    from interface.routes import her_own_time as route

    asked = []

    class Engine:
        async def execute(self, name, params, context=None):
            asked.append((name, params, context))
            return {"ok": True, "results": []}

    monkeypatch.setattr(capability_engine, "live_capability_engine", lambda: Engine())
    assert asyncio.run(route._search("limpets"))["ok"] is True
    ((name, params, context),) = asked
    assert name == "web_search" and params == {"query": "limpets", "num_results": route.RESULTS}
    assert context["source"] == route.ORIGIN and context["autonomous"] is True
    assert context["source_candidates_only"] is True

    monkeypatch.setattr(capability_engine, "live_capability_engine", lambda: None)
    assert asyncio.run(route._search("limpets"))["ok"] is False, "with no engine, nothing is searched"


@pytest.mark.asyncio
async def test_the_final_checked_answer_is_checkpointed_before_returning():
    checkpoints = []

    async def unresolved(_question):
        return None

    async def publication(_question):
        return [HOMING]

    async def assess(question, material):
        assert question == QUESTION and material == (checkpoints[-1].questions[0].material[0],)
        return CHECKED

    inquiry = Inquiry(QUESTION)

    async def save():
        checkpoints.append(Inquiry.of(inquiry.kept()))

    await investigate_one(
        inquiry, resolve=unresolved, assess=assess, resources=[InquiryResource("publication", publication, 1.0)],
        seen=lambda _: None, checkpoint=save,
    )
    assert [snapshot.questions[0].stands for snapshot in checkpoints] == ["partly", "answered"]
    assert checkpoints[-1].questions[0].evidence == CHECKED



def test_the_work_view_projects_current_evidence_without_rewriting_history():
    from dataclasses import replace

    from interface.routes.her_own_time import _current_inquiry_view

    facts = {
        "stands": "answered", "answer": CHECKED.answer, "where": HOMING.url,
        "evidence": replace(CHECKED, valid_on="2000-01-01"),
    }
    expired = Question(QUESTION, QUESTION, **facts)
    inquiry = Inquiry(QUESTION, [expired])
    assert _current_inquiry_view(inquiry) == {
        "about": QUESTION, "met": 0.0, "done": False,
        "questions": [{"question": QUESTION, "stands": "open", "answer": "", "where": ""}],
    }
    assert expired.answer == CHECKED.answer
    expired.evidence = CHECKED
    view = _current_inquiry_view(inquiry)
    assert view["done"] is True and view["met"] == 1.0
    assert view["questions"][0]["answer"] == CHECKED.answer
