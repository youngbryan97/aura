from __future__ import annotations

import asyncio
import json
import time
from threading import Lock

import pytest


def _blank_engine(tmp_path):
    from core.epistemics.inquiry_engine import InquiryEngine

    engine = InquiryEngine.__new__(InquiryEngine)
    engine._questions = []
    engine._settled = []
    engine._db_path = tmp_path / "inquiry_journal.json"
    engine._epistemic = None
    engine._journal_writer = Lock()
    engine._research_task = None
    engine.running = False
    return engine


def test_inquiry_engine_quarantines_corrupt_journal(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine as module

    calls = []

    def fake_record_degradation(subsystem, error, **kwargs):
        calls.append((subsystem, error, kwargs))

    engine = _blank_engine(tmp_path)
    engine._db_path.write_text("{not valid json", encoding="utf-8")

    monkeypatch.setattr(module, "record_degradation", fake_record_degradation)

    engine._load()

    assert engine._questions == []
    assert not engine._db_path.exists()
    assert list(tmp_path.glob("inquiry_journal.corrupt-*.json"))
    assert calls
    assert calls[-1][0] == "inquiry_engine"
    assert "quarantined corrupt store" in calls[-1][2]["action"]


def test_inquiry_engine_load_sanitizes_persisted_questions(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine as module

    calls = []

    def fake_record_degradation(subsystem, error, **kwargs):
        calls.append((subsystem, error, kwargs))

    now = time.time()
    engine = _blank_engine(tmp_path)
    engine._db_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "q1",
                        "question": "What is robust autonomy?",
                        "domain": "agency",
                        "urgency": 7,
                        "opened_at": now - 10,
                        "last_active": now + 1000,
                        "evidence": [
                            {"content": "A", "source": "test", "weight": 5, "confidence": -3},
                            "bad evidence",
                        ],
                    }
                ],
                "settled": [{"question": "", "domain": "bad"}],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(module, "record_degradation", fake_record_degradation)

    engine._load()

    assert len(engine._questions) == 1
    question = engine._questions[0]
    assert question.urgency == 1.0
    assert question.last_active <= time.time()
    assert len(question.evidence) == 1
    assert question.evidence[0].weight == 1.0
    assert question.evidence[0].confidence == 0.0
    assert any("skipped invalid" in call[2]["action"] for call in calls)


def test_research_settles_only_from_checked_answer(tmp_path):
    engine = _blank_engine(tmp_path)
    q = engine.open_question("17 * 23 + 4 = 395", "arithmetic")

    asyncio.run(engine._research_question(q))

    assert engine.get_active_question() is None
    assert q.status == "settled"
    assert q.answer_evidence is not None
    assert q.answer_evidence.matches(q.question)
    assert q.answer_evidence.readings[0].address.startswith("program:")
    engine._settled.clear()
    engine._load()
    assert engine.get_status()["settled"] == 1


def test_local_read_cannot_settle_a_question(monkeypatch, tmp_path):
    from core.cognition.asking_her_sources import LIBRARY, MEMORY, SourceRead, Told
    from core.epistemics import inquiry_engine as module
    from core.epistemics.checked_answer import AnswerEvidence, Reading

    engine = _blank_engine(tmp_path)
    q = engine.open_question("What happened in the workshop?", "work")
    wrong_answer = AnswerEvidence("Another question?", "Yes.", (Reading("program:other", "digest"),))
    monkeypatch.setattr(module, "checked_answer", lambda _: wrong_answer)
    at = time.time()

    async def read_locally(question):
        assert question == q.question
        return (
            SourceRead(LIBRARY, "complete", at, (
                Told(question, LIBRARY, "Work notes", "The machine stopped.", at, "library:document/192"),
            )),
            SourceRead(MEMORY, "unavailable", at),
        )

    monkeypatch.setattr(module, "read_local_sources", read_locally)
    asyncio.run(engine._research_question(q))

    assert q.status == "open"
    assert q.answer_evidence is None
    assert q.research_attempts == 0
    assert [entry["status"] for entry in q.local_reads] == ["complete", "unavailable"]
    assert q.local_reads[0]["sources"][0]["address"] == "library:document/192"
    assert not q.told and not q.possible
    assert "passages awaiting interpretation: 1" in q.to_context_snippet()
    engine._questions.clear()
    engine._load()
    assert engine.get_active_question().local_reads == q.local_reads


@pytest.mark.asyncio
@pytest.mark.parametrize("source_status", ["empty", "unavailable"])
async def test_inquiry_stops_spending_its_budget_and_remembers_why(monkeypatch, tmp_path, source_status):
    from core.cognition.asking_her_sources import LIBRARY, MEMORY, SourceRead
    from core.epistemics import inquiry_engine as module

    engine = _blank_engine(tmp_path)
    question = engine.open_question("How did the landslide begin?", "geology")
    monkeypatch.setattr(engine, "MAX_RESEARCH_ATTEMPTS", 2)
    monkeypatch.setattr(module, "checked_answer", lambda _: None)
    monkeypatch.setattr(module, "_held_publications", lambda _: [])
    monkeypatch.setattr(module, "checked_passage_answer", lambda *_: None)
    monkeypatch.setattr(module, "_local_publications", lambda *_: [])
    calls = []

    async def reconcile():
        return None

    async def read_locally(asked):
        calls.append(asked)
        return tuple(SourceRead(source, source_status, time.time()) for source in (LIBRARY, MEMORY))

    monkeypatch.setattr(engine, "_reconcile_verified_disputes", reconcile)
    monkeypatch.setattr(module, "read_local_sources", read_locally)
    await engine._research_once()
    assert question.status == "open"
    await engine._research_once()
    assert question.status == "suspended"
    assert question.research_rounds == 2
    assert question.research_attempts == (2 if source_status == "empty" else 0)
    assert question.answer_evidence is None
    assert question.suspension_reason
    assert engine.get_status()["active_questions"] == 0
    assert engine.get_status()["suspended_questions"] == 1

    engine._questions.clear()
    engine._load()
    [restored] = engine._questions
    assert restored.suspension_reason == question.suspension_reason
    await engine._research_once()
    assert engine.get_active_question() is None
    assert calls == [question.question, question.question]


@pytest.mark.asyncio
@pytest.mark.parametrize("second_kind", ["independent", "canonical_copy", "stale", "unproven"])
async def test_inquiries_check_the_original_publications_after_library_reload(tmp_path, monkeypatch, second_kind):
    from core.agency.her_inquiries import Inquiry, Question
    from core.container import ServiceContainer
    from core.epistemics import inquiry_engine as module
    from core.epistemics.what_she_has_verified import source_text_digest
    from core.knowledge import local_corpus
    from core.search.research_pipeline import (
        ResearchSearchPipeline,
        SearchArtifactStore,
        SearchHit,
        SearchPage,
    )
    from interface.routes import her_own_time

    claim = "Copper conducts electricity"
    first = "https://nist.gov/measured-properties"
    second = "https://britannica.com/science/conductivity"
    requested = "https://example.org/redirect-to-measurements"
    now = time.time()
    corpus_path = tmp_path / "corpus.db"
    writer = local_corpus.LocalCorpusStore(corpus_path)
    writer.add_documents([("Tin", "Tin is a metal.", "wikipedia")])
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: writer)
    monkeypatch.setattr(ServiceContainer, "get", lambda *_args, **kwargs: kwargs.get("default"))
    monkeypatch.setattr(module, "checked_answer", lambda _: None)
    monkeypatch.setattr(module, "told_about", lambda *args, **kwargs: [])
    monkeypatch.setattr(her_own_time, "_checked_answer", lambda _: None)

    async def no_web(_question):
        return []

    monkeypatch.setattr(her_own_time, "_pages", no_web)

    search = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    materials = (f"{claim}. Measurements cover several samples.",
                 f"{claim}. This report describes conduction in common metals.")
    pages = [
        SearchPage(requested, "Copper measurements", materials[0], fetched_at=now, resolved_url=first),
        SearchPage(second, "Copper conductivity", materials[1],
                   fetched_at=now - 172800 if second_kind == "stale" else now,
                   resolved_url="" if second_kind == "unproven" else second,
                   canonical_url=first if second_kind == "canonical_copy" else ""),
    ]
    hits = [SearchHit(page.title, page.url) for page in pages]
    chunks = search._rerank_chunks(claim, [claim], pages, hits)
    artifact = search._result_to_artifact({"query": claim, "chunks": chunks}, freshness_seconds=3600)
    await search._retain_artifact(artifact, {})
    reopened = local_corpus.LocalCorpusStore(corpus_path)
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: reopened)

    engine = _blank_engine(tmp_path)
    question = engine.open_question(claim, "materials")
    await engine._research_question(question)
    assert (question.status == "settled") == (second_kind == "independent")

    own = Inquiry(claim, [Question(claim, claim)])
    for _ in range(3):
        await her_own_time._looks(own, lambda _: None)
    settled = question.answer_evidence
    assert (settled is not None) == (second_kind == "independent")
    assert own.questions[0].evidence == settled

    if settled is not None:
        assert {basis.address: basis.digest for basis in settled.readings} == {
            first: source_text_digest(materials[0]),
            second: source_text_digest(materials[1]),
        }
        assert all(basis.read_on == time.strftime("%Y-%m-%d", time.localtime(now)) for basis in settled.readings)
        assert own.questions[0].material[0].url in {first, second}
        assert any(page.related_urls == (requested,) for page in own.questions[0].material)


def test_legacy_model_settlement_is_retained_without_checked_credit(tmp_path):
    engine = _blank_engine(tmp_path)
    engine._db_path.write_text(json.dumps({"settled": [{
        "id": "historical",
        "question": "What happened in the workshop?",
        "provisional_answer": "A confident model draft.",
        "confidence": 1,
        "status": "settled",
    }]}), encoding="utf-8")

    engine._load()

    assert engine.get_status()["settled"] == 0
    assert engine._settled[0].evidence[0].content == "A confident model draft."
    assert engine._settled[0].evidence[0].weight == 0


def test_registered_service_lifecycle_starts_and_stops_local_research(monkeypatch, tmp_path):
    from core.container import ServiceContainer
    from core.epistemics import inquiry_engine as module

    engine = _blank_engine(tmp_path)
    settled = asyncio.Event()
    question = engine.open_question("17 * 23 + 4 = 395", "arithmetic")

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    monkeypatch.setattr(module, "background_loop_start_allowed", lambda: True)
    monkeypatch.setattr(module, "background_activity_allowed", lambda _: True)
    monkeypatch.setattr(engine, "RESEARCH_INTERVAL", 0.001)
    research = engine._research_question

    async def observe(q):
        await research(q)
        settled.set()

    monkeypatch.setattr(engine, "_research_question", observe)

    async def exercise():
        await engine.on_start_async()
        try:
            await asyncio.wait_for(settled.wait(), timeout=5)
        finally:
            await engine.stop()

    asyncio.run(exercise())

    assert question.answer_evidence.matches(question.question)
    assert engine._research_task.done()
    assert engine.running is False


def test_verified_dispute_supplies_an_exact_local_inquiry(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine, what_she_has_verified
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED,
        SUPPORTED,
        VerifiedFacts,
        source_text_digest,
    )

    store = VerifiedFacts(tmp_path / "facts.json")
    for module in (inquiry_engine, what_she_has_verified):
        monkeypatch.setattr(module, "her_verified_facts", lambda: store)
    elder = _blank_engine(tmp_path)
    reads = []

    async def read_local(question):
        reads.append(question)
        return ()

    monkeypatch.setattr(inquiry_engine, "read_local_sources", read_local)
    claim = "The capital of  Australia is Canberra."

    def record(url, verdict, material):
        store.attest(claim, url, verdict, quote=material, source_digest=source_text_digest(material))

    record("https://www.reuters.com/a", SUPPORTED, "Report A supports that proposition.")
    asyncio.run(elder._research_once())
    assert reads == []
    record("https://www.bbc.com/b", CONTRADICTED, "Report B contradicts that proposition.")
    asyncio.run(elder._research_once())
    assert reads == [claim]
    (q,) = elder._questions
    assert q.question == claim and q.answer_evidence is None
    assert [reading.address for reading in q.opposing_readings] == [
        "https://www.reuters.com/a", "https://www.bbc.com/b",
    ]

    restored = _blank_engine(tmp_path)
    restored._load()
    assert restored._questions[0].opposing_readings == q.opposing_readings
    record("https://www.australia.gov.au/c", SUPPORTED, "A public record independently supports it.")
    asyncio.run(restored._research_once())
    assert restored._questions == []
    (settled,) = restored._settled
    assert settled.answer_evidence.matches(claim)
    assert reads == [claim]


def test_active_inquiry_uses_exact_readings_already_retrieved_from_the_web(monkeypatch, tmp_path):
    from core.cognition.asking_her_sources import WEB, Told
    from core.epistemics import inquiry_engine as module
    from core.epistemics.what_she_has_verified import source_text_digest

    engine = _blank_engine(tmp_path)
    question = engine.open_question("Copper conducts electricity", "material properties")
    claim = question.question
    now = time.time()

    def held(subject, *, sources, exact):
        assert (subject, sources, exact) == (claim, (WEB,), True)
        pages = (("https://nist.gov/measured-properties", f"{claim}. The study used an electrical circuit."),
                 ("https://britannica.com/science/conductivity", f"{claim}. Other examples are given below."))
        return [Told(subject, WEB, url, material, now, url, source_text_digest(material), publication_passage=material)
                for url, material in pages]

    def no_new_read(_question):
        pytest.fail("already observed publications settle the question before further retrieval")

    monkeypatch.setattr(module, "checked_answer", lambda _: None)
    monkeypatch.setattr(module, "told_about", held)
    monkeypatch.setattr(module, "read_local_sources", no_new_read)
    asyncio.run(engine._research_question(question))

    assert question.status == "settled"
    assert question.answer_evidence is not None
    assert len(question.answer_evidence.readings) == 2
    assert question.answer_evidence.matches(claim)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_note", [False, True])
@pytest.mark.parametrize("interrupt_at", ["cancel", "check", "checkpoint"])
async def test_interrupted_inquiry_rechecks_retained_library_evidence(monkeypatch, tmp_path, replace_note, interrupt_at):
    from core.cognition.asking_her_sources import LIBRARY, MEMORY, SourceRead, Told
    from core.epistemics import inquiry_engine as module
    from core.epistemics import what_she_has_verified as verified
    from core.knowledge import local_corpus

    engine = _blank_engine(tmp_path)
    claim = "Copper conducts electricity"
    question = engine.open_question(claim, "materials")
    now = time.time()
    digest = verified.source_text_digest
    web = verified.SourceReading.from_material(
        f"{claim}. Conductivity varies with temperature.", "https://www.nist.gov/conductivity",
        read_at=time.strftime("%Y-%m-%d"),
    )
    original = f"{claim}. The experiment compared three metals."
    note = "A retained note about copper and its uses."
    store = local_corpus.LocalCorpusStore(tmp_path / "library.sqlite3")
    url = "https://www.britannica.com/science/copper"
    publication = local_corpus.PublishedPassage(original, url, digest(original), now)
    assert store.add_retained_document("Copper experiment", note, artifact_id="copper", publication=publication)
    hit, = store.search("copper", witness_documents=True)
    retained = Told(claim, LIBRARY, "Copper experiment", note, now, f"library:document/{hit.doc_id}",
                    hit.document_digest, library_document_id=hit.doc_id)

    async def read_locally(subject):
        assert subject == claim
        return (SourceRead(LIBRARY, "complete", now, (retained,)), SourceRead(MEMORY, "unavailable", now))

    def interrupted(_claim, readings):
        if readings:
            if interrupt_at == "checkpoint":
                pytest.fail("the checker received observations before they were made durable")
            if interrupt_at == "check":
                raise OSError("publication checker unavailable")
            raise asyncio.CancelledError
        return None

    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: store)
    monkeypatch.setattr(verified, "her_verified_facts", lambda: verified.VerifiedFacts(tmp_path / "facts.json"))
    monkeypatch.setattr(module, "checked_answer", lambda _: None)
    monkeypatch.setattr(module, "_held_publications", lambda _: [])
    monkeypatch.setattr(module, "read_local_sources", read_locally)
    check = module.checked_passage_answer
    monkeypatch.setattr(module, "checked_passage_answer", interrupted)
    if interrupt_at == "checkpoint":
        write = module.atomic_write_text
        failed = False

        def fail_checkpoint_once(path, content):
            nonlocal failed
            if not failed and json.loads(content)["questions"][0]["source_check_pending"]:
                failed = True
                raise OSError("durable store unavailable")
            return write(path, content)

        monkeypatch.setattr(module, "atomic_write_text", fail_checkpoint_once)
    if interrupt_at == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await engine._research_question(question)
    else:
        await engine._research_question(question)

    restored = _blank_engine(tmp_path)
    restored._load()
    [pending] = restored._questions
    rounds_before_resume = int(interrupt_at != "cancel")
    assert pending.source_check_pending and pending.research_rounds == rounds_before_resume
    assert pending.research_attempts == 0
    assert pending.local_publication_witnesses == [(hit.doc_id, digest(note))]
    if replace_note:
        with store._connect_rw() as conn:
            conn.execute("UPDATE docs_fts SET body = ? WHERE rowid = ?", ("A different note", hit.doc_id))

    async def no_second_read(_):
        pytest.fail("resume the existing evidence check before attempting a new source read")

    monkeypatch.setattr(module, "read_local_sources", no_second_read)
    monkeypatch.setattr(module, "checked_passage_answer", check)
    monkeypatch.setattr(module, "_held_publications", lambda _: [web])
    await restored._research_question(pending)

    assert pending.research_rounds == rounds_before_resume + 1 and not pending.source_check_pending
    if replace_note:
        assert pending.status == "open" and pending.answer_evidence is None
    else:
        assert pending.status == "settled" and pending.answer_evidence.matches(claim)
        assert {reading.address for reading in pending.answer_evidence.readings} == {url, web.url}


@pytest.mark.asyncio
async def test_scheduler_visits_questions_in_each_researchable_state(tmp_path, monkeypatch):
    engine = _blank_engine(tmp_path)
    questions = [engine.open_question(state, "test") for state in ("open", "forming", "contested", "suspended")]
    for question in questions:
        question.status = question.question

    seen = []

    async def reconcile():
        return None

    async def research(question):
        seen.append(question.status)
        question.last_research_at = time.time()

    monkeypatch.setattr(engine, "_reconcile_verified_disputes", reconcile)
    monkeypatch.setattr(engine, "_research_question", research)
    for _ in range(3):
        await engine._research_once()

    assert seen == [question.status for question in questions[:3]]


@pytest.mark.asyncio
async def test_queued_goal_restores_and_enters_a_released_research_slot(tmp_path, monkeypatch):
    engine = _blank_engine(tmp_path)
    for index in range(engine.MAX_ACTIVE):
        await engine.open_question_async(f"Where was sensor {index} calibrated?", "test", urgency=0.8)

    goal = "Which replacement cable fits the microscope?"
    pending = await engine.investigate_goal_async(goal)
    assert pending.status == "queued"
    restored = _blank_engine(tmp_path)
    restored._load()
    held = restored._get_by_id(pending.id)
    assert held is not None and held.question == goal and held.status == "queued"

    # An existing investigation reaches the end of its research budget.
    admitted = restored.get_active_question()
    admitted.research_rounds = restored.MAX_RESEARCH_ATTEMPTS - 1

    async def local_sources(_question):
        return ()

    monkeypatch.setattr("core.epistemics.inquiry_engine.read_local_sources", local_sources)
    await restored._research_question(admitted)
    assert admitted.status == "suspended" and held.status == "open"

    restarted = _blank_engine(tmp_path)
    restarted._load()
    assert restarted._get_by_id(pending.id).status == "open"
    assert restarted._get_by_id(admitted.id).status == "suspended"
    assert restarted.get_status()["active_questions"] == engine.MAX_ACTIVE


@pytest.mark.asyncio
async def test_an_unserved_inquiry_gets_a_read_before_higher_urgency_retries(tmp_path, monkeypatch):
    engine = _blank_engine(tmp_path)
    monkeypatch.setattr(engine, "MAX_ACTIVE", 2)
    higher = [await engine.open_question_async(f"Where is reading {index} kept?", "test", 1.0) for index in range(2)]
    waiting = await engine.open_question_async("Which cable fits the microscope?", "test", 0.1)
    assert waiting.status == "queued"
    sought = []

    async def local_sources(question):
        sought.append(question)
        return ()

    monkeypatch.setattr("core.epistemics.inquiry_engine.read_local_sources", local_sources)
    for _ in range(3):
        await engine._research_once()

    assert sought == [q.question for q in (*higher, waiting)]
    assert waiting.research_rounds == 1


@pytest.mark.asyncio
async def test_startup_seeding_saves_once_and_off_the_loop(tmp_path, monkeypatch):
    from threading import get_ident
    from types import SimpleNamespace

    engine = _blank_engine(tmp_path)
    gaps = [
        SimpleNamespace(seed_question="What is known of spruce?", domain="botany", urgency=1.0),
        SimpleNamespace(seed_question="How flexible are tungsten rods?", domain="materials", urgency=1.0),
    ]
    engine._epistemic = SimpleNamespace(get_urgent_gaps=lambda **_: gaps)
    foreground = get_ident()
    original_save = engine._save
    saves = []

    def save():
        assert get_ident() != foreground
        saves.append(1)
        original_save()

    monkeypatch.setattr(engine, "_save", save)
    await engine._seed_from_epistemic()
    await engine._seed_from_epistemic()

    assert saves == [1]
    assert len(json.loads(engine._db_path.read_text())["questions"]) == 2



@pytest.mark.asyncio
async def test_epistemic_seeding_keeps_distinct_claims_and_restores_settled_scope(tmp_path):
    from types import SimpleNamespace

    from core.epistemics.checked_answer import AnswerEvidence, Reading

    engine = _blank_engine(tmp_path)
    measured = engine.open_question("The sensor detected methane.", "geology")
    receipt = AnswerEvidence(measured.question, "Evidence supports methane.",
                             (Reading("library:observation", "sha256:reading"),))
    engine._settle_checked_question(measured, receipt)
    engine._save()

    restored = _blank_engine(tmp_path)
    restored._load()
    needed = [
        ("The sensor detected methane.", "geology"),
        ("The sensor detected methane.", "astronomy"),
        ("The sensor detected no methane.", "astronomy"),
    ]
    restored._epistemic = SimpleNamespace(get_urgent_gaps=lambda **_: [
        SimpleNamespace(seed_question=question, domain=domain, urgency=1.0) for question, domain in needed
    ])
    await restored._seed_from_epistemic()
    await restored._seed_from_epistemic()
    assert [(row.question, row.domain) for row in restored._questions] == needed[1:]
    assert restored._settled[0].answer_evidence == receipt
