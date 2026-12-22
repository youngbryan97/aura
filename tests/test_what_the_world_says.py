"""She reads what a turn names before answering it.

LIVE 2026-10-03: asked which was better, Bam's 83-point game or Kobe's 81, she
said the 83 never happened while her offline Wikipedia held the article; asked
to Google it, she searched for the film "It"; sent a Wikipedia link, she said
she could not open links.
"""

from __future__ import annotations

from pathlib import Path
import asyncio
from dataclasses import dataclass

import pytest

from core.cognition import evidence_relevance
from core.conversation.what_the_world_says import (
    gather_world_evidence,
    passage_of,
    referent_phrases,
    wikipedia_title,
)
from core.language.search_request import read_search_request
from core.runtime.desktop_objective_intent import looks_like_desktop_objective

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())

BAM = "On March 10, 2026, Bam Adebayo scored 83 points for the Miami Heat.\n\nBackground.\nHe was in his ninth season."
KOBE = "On January 22, 2006, Kobe Bryant scored 81 points for the Los Angeles Lakers."


@dataclass
class _Hit:
    title: str
    doc_id: int
    source: str = "wikipedia"
    snippet: str = ""


class _Corpus:
    """Two articles, found by any query naming them."""

    docs = {1: ("Bam Adebayo's 83-point game", BAM), 2: ("Kobe Bryant's 81-point game", KOBE)}

    def __init__(self):
        self.queries: list[str] = []

    def search(self, query, limit=5, **_):
        self.queries.append(query)
        return [_Hit(title, doc) for doc, (title, _text) in self.docs.items() if title.split()[0].rstrip("'s") in query][:limit]

    def body(self, doc_id, **_):
        return self.docs[doc_id][1]

    def by_title(self, title, **_):
        return next((_Hit(t, d) for d, (t, _x) in self.docs.items() if t == title), None)


@pytest.fixture
def judge(monkeypatch):
    """Bears on the question when it shares a name with it; scores say how near."""

    def assess(question, passages):
        verdicts = []
        for passage in passages:
            shared = any(name in passage and name in question for name in ("Bam", "Kobe", "Heat"))
            score = 0.75 if shared else 0.55
            verdicts.append(evidence_relevance.EvidenceAlignment(score >= 0.5, True, score, 0.5, (), "stand-in"))
        return verdicts

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", assess)


def test_each_thing_named_is_its_own_query_and_keeps_its_numbers() -> None:
    assert referent_phrases("Which was better, Bam’s 83 point game or Kobe’s 81 point game?") == [
        "Bam 83 point game",
        "Kobe 81 point game",
    ]
    assert referent_phrases("How are you feeling tonight?") == []
    assert wikipedia_title("https://en.wikipedia.org/wiki/Bam_Adebayo%27s_83-point_game") == "Bam Adebayo's 83-point game"
    assert passage_of(BAM, ["ninth"]).startswith("On March 10, 2026")


def test_a_question_about_named_things_reads_them_from_the_offline_corpus(judge) -> None:
    corpus = _Corpus()
    evidence = asyncio.run(gather_world_evidence("Which was better, Bam’s 83 point game or Kobe’s 81 point game?", store=corpus))
    assert {source.title for source in evidence.sources} == {"Bam Adebayo's 83-point game", "Kobe Bryant's 81-point game"}
    assert evidence.searched == []
    rendered = evidence.render()
    assert "scored 83 points" in rendered and "offline Wikipedia" in rendered


def test_unrequested_evidence_must_score_where_matched_pairs_do(monkeypatch) -> None:
    """Between the judge's boundary and its matched floor: admitted only when asked for."""

    def assess(question, passages):
        return [
            evidence_relevance.EvidenceAlignment(True, True, 0.6 if "Kobe" in passage else 0.8, 0.5, (), "stand-in")
            for passage in passages
        ]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", assess)
    corpus = _Corpus()
    unasked = asyncio.run(gather_world_evidence("Bam’s 83 or Kobe’s 81?", store=corpus))
    assert [source.title for source in unasked.sources] == ["Bam Adebayo's 83-point game"]

    async def search(query):
        return []

    asked = asyncio.run(gather_world_evidence("look up Bam’s 83 or Kobe’s 81", store=corpus, search=search))
    assert {source.title for source in asked.sources} == {"Bam Adebayo's 83-point game", "Kobe Bryant's 81-point game"}


def test_a_link_is_read_and_a_wikipedia_link_survives_the_network(judge) -> None:
    corpus = _Corpus()

    async def fetch(url):
        return {"title": "Bam Adebayo's 83-point game - Wikipedia", "url": url, "text": BAM}

    url = "https://en.wikipedia.org/wiki/Bam_Adebayo%27s_83-point_game"
    read = asyncio.run(gather_world_evidence(url, store=corpus, fetch=fetch))
    assert read.read == [url] and read.sources[0].origin == "the page you sent"

    async def offline(url):
        return None

    copy = asyncio.run(gather_world_evidence(url, store=corpus, fetch=offline))
    assert copy.sources[0].origin == "offline Wikipedia copy of the page you sent" and copy.unreadable == []
    gone = asyncio.run(gather_world_evidence("https://example.com/nothing", store=corpus, fetch=offline))
    assert gone.unreadable == ["https://example.com/nothing"] and "COULD NOT READ" in gone.render()


def test_denied_document_is_skipped_before_its_network_and_offline_read(judge):
    corpus = _Corpus()
    excluded = "https://en.wikipedia.org/wiki/Bam_Adebayo%27s_83-point_game"
    admitted = "https://example.org/report"
    fetched = []

    async def fetch(url):
        fetched.append(url)
        return {"title": "Report", "url": url, "text": "A documented observation."}

    evidence = asyncio.run(gather_world_evidence(
        f"Read {admitted}. Do not consult {excluded}.", store=corpus, fetch=fetch,
    ))
    assert fetched == [admitted]
    assert [source.location for source in evidence.sources] == [admitted]
    assert not evidence.unreadable


def test_google_it_searches_for_what_it_points_at(judge) -> None:
    corpus = _Corpus()
    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return [{"title": "Heat's Bam Adebayo scores 83", "url": "https://news.example/bam", "text": "Bam Adebayo scored 83 points."}]

    evidence = asyncio.run(gather_world_evidence("Google it. Bam had an 83 point game", store=corpus, search=search))
    assert asked == ["Bam had an 83 point game"]
    assert evidence.searched == asked and evidence.read == ["https://news.example/bam"]
    asyncio.run(gather_world_evidence("look it up", previous_request="Did Bam score 83?", store=corpus, search=search))
    assert asked[-1] == "Did Bam score 83?"


def test_nothing_is_sent_to_a_search_engine_unasked(judge) -> None:
    corpus = _Corpus()
    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return []

    asyncio.run(gather_world_evidence("My friend Sarah thinks Bam is overrated", store=corpus, search=search))
    assert asked == []


def test_finding_something_out_is_research_unless_an_app_or_her_own_place_is_named() -> None:
    assert read_search_request("Google Bam’s 83 point game. I’m telling you he had one").query == "Bam’s 83 point game"
    assert read_search_request("search my files for the budget").local_place == "file"
    assert not read_search_request("How are you?").asked
    assert not looks_like_desktop_objective("Google it. Bam had an 83 point game")
    assert looks_like_desktop_objective("open safari and google the weather")
    assert looks_like_desktop_objective("search my files for the budget spreadsheet")


@pytest.mark.parametrize(("instruction", "topic"), [
    ("Search the web for", "how human memory works"),
    ("Google", "the history of file systems"),
    ("Search online for", "how displays handle colors"),
])
def test_a_lookup_target_cannot_override_the_source_addressed_by_its_instruction(instruction, topic, judge):
    request = f"{instruction} {topic}"
    asked = read_search_request(request)
    assert asked.about_the_world and asked.query == topic
    calls = []

    async def search(query):
        calls.append(query)
        return []

    asyncio.run(gather_world_evidence(request, store=_Corpus(), search=search))
    assert calls == [topic]


def test_another_clause_cannot_loan_its_source_to_the_selected_lookup():
    asked = read_search_request("Search my files for the receipt. Search the web for how email works.")
    assert asked.local_place == "file" and not asked.about_the_world
    external = read_search_request("Find out who won. My email is private.")
    assert external.about_the_world and external.query == "who won"
    separate = read_search_request("Search the web. What did my doctor email me?")
    assert separate.local_place == "email" and not separate.about_the_world


def test_the_sources_travel_beside_the_message_and_reach_only_her_reply() -> None:
    """Appended to the message they were read as material the person supplied."""
    from core.brain.inference_gate_turn_serving import _ServesTheTurn
    from core.conversation.turn_evidence_custody import (
        bind_turn_evidence_custody,
        record_turn_world_evidence,
        turn_world_evidence,
    )

    async def blocks(visible: str) -> list[str]:
        _ambient, task = await _ServesTheTurn._generate_with_metadata_sink_task_grounding_blocks(
            {}, [], False, "", "", None, visible,
        )
        return task

    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        assert record_turn_world_evidence("[SOURCE 1: offline Wikipedia] Bam Adebayo scored 83 points.")
        assert turn_world_evidence() == ("[SOURCE 1: offline Wikipedia] Bam Adebayo scored 83 points.",)
        assert any("scored 83 points" in block for block in asyncio.run(blocks("Bam or Kobe?")))
        assert not any("scored 83 points" in block for block in asyncio.run(blocks("")))
    assert turn_world_evidence() == ()


def _delivered_with_sources(evidence):
    import json

    from core.conversation.answer_provenance import answer_provenance_from_turn
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, record_turn_world_source

    answer = "Here is what the documents say."
    with bind_turn_evidence_custody(session_id="session-a", turn_id="lookup-turn"):
        for source in evidence.sources:
            assert record_turn_world_source(source)
        receipt = answer_provenance_from_turn(answer)
    return {"aura": answer, "session_id": "session-a", "answer_provenance": json.loads(json.dumps(receipt.to_dict()))}


def test_what_did_you_learn_reads_back_the_delivered_answers_sources(judge) -> None:
    from core.conversation.answer_provenance import select_prior_delivered_answer
    from core.conversation.what_the_world_says import WorldEvidence, answer_from_earlier_reading

    looked_up = asyncio.run(gather_world_evidence("Did Bam score 83?", store=_Corpus()))
    delivered = _delivered_with_sources(looked_up)
    prior = select_prior_delivered_answer([delivered], session_id="session-a")

    asked = WorldEvidence()
    assert answer_from_earlier_reading(asked, "What did you learn?", prior)
    assert asked.sources[0].origin == "available to the answer being asked about (offline Wikipedia)"
    assert "scored 83 points" in asked.render()
    assert select_prior_delivered_answer([delivered], session_id="session-b") is None
    later = {"session_id": "session-a", "aura": "I am doing well."}
    assert select_prior_delivered_answer([delivered, later], session_id="session-a") is None
    assert not answer_from_earlier_reading(WorldEvidence(), "what did you learn about physics in school", prior)
    assert not answer_from_earlier_reading(WorldEvidence(), "What did you say?", prior)


def test_her_training_ledger_does_not_answer_a_question_about_a_lookup(monkeypatch) -> None:
    from core.conversation import turn_evidence_custody
    from core.learning import learning_selfreport

    report = learning_selfreport.LearningSelfReport()
    monkeypatch.setattr(report, "_build_block", lambda: "LEARNING STATUS")
    monkeypatch.setattr(turn_evidence_custody, "turn_world_evidence", lambda: ("source 1: offline Wikipedia",))
    assert report.get_context_injection("what did you learn") == ""
    assert report.get_context_injection("have you been training lately?") == "LEARNING STATUS"
    monkeypatch.setattr(turn_evidence_custody, "turn_world_evidence", lambda: ())
    assert report.get_context_injection("what did you learn") == "LEARNING STATUS"


def test_what_the_grammar_reads_exactly_teaches_the_learned_surfaces(judge, monkeypatch) -> None:
    from core.language import search_request

    for surface in (search_request._FINDS_OUT, search_request._ASKS_WHAT_WAS_FOUND):
        monkeypatch.setattr(surface, "positives", surface.positives)

    async def search(query):
        return [{"title": "Bam scores 83", "url": "https://news.example/bam", "text": "Bam Adebayo scored 83 points."}]

    asyncio.run(gather_world_evidence("Look up Bam's 83 point game", store=_Corpus(), search=search))
    # The find-out surface reads what a request asks for from descriptions, and a taught request carries its topic: it
    # is not taught (core/language/search_request.py, teach_from_the_floor).
    assert "Look up Bam's 83 point game" not in search_request._FINDS_OUT.positives
    search_request.teach_from_the_floor("so what did you find?")
    assert "so what did you find?" in search_request._ASKS_WHAT_WAS_FOUND.positives
    search_request.teach_from_the_floor("How are you feeling tonight?")
    assert "How are you feeling tonight?" not in search_request._FINDS_OUT.positives


def test_a_page_is_read_from_its_prose_not_its_menu() -> None:
    """LIVE 2026-10-03: the passage of a fetched Wikipedia page was its navigation."""
    menu = "\n".join(["Jump to content", "Main menu", "Navigation", "Main page", "Contents", "Search", "Log in"] * 3)
    caption = "The Kaseya Center in Miami, where the game took place."
    lead = (
        "On March 10, 2026, Bam Adebayo scored 83 points for the Miami Heat. "
        "It is the second-highest total in NBA history."
    )
    reaction = "After the game, Heat head coach Erik Spoelstra called it an absolutely surreal night."
    page = f"{menu}\n{caption}\n{lead}\nHeading\n{reaction}"
    bare = passage_of(page)
    assert "On March 10, 2026" in bare and "Main menu" not in bare and "Log in" not in bare
    assert "Spoelstra" in passage_of(page, ["Spoelstra"])


def test_an_offline_source_says_when_the_copy_was_taken(judge, tmp_path) -> None:
    """Without the date she cannot tell an event the copy predates from one that never happened."""
    from core.knowledge.local_corpus import LocalCorpusStore

    class _Dated(_Corpus):
        def snapshot_date(self):
            return "2026-07-03"

    evidence = asyncio.run(gather_world_evidence("Did Bam score 83?", store=_Dated()))
    assert evidence.sources[0].origin == "offline Wikipedia, as of 2026-07-03"

    (tmp_path / "ingest.log").write_text("2026-07-03 16:34:41,149 INFO ingest progress: 20000 pages\n")
    assert LocalCorpusStore(tmp_path / "corpus.db").snapshot_date() == "2026-07-03"


def test_a_question_the_offline_copy_answers_only_in_part_is_looked_up(judge, monkeypatch) -> None:
    """LIVE 2026-10-03: the Kaseya Center's cost was not in the offline article, and nothing looked further."""
    from core.cognition import evidence_relevance as relevance

    monkeypatch.setattr(relevance, "matched_alignment_median", lambda: 0.78)
    # Her encoder's reading of which questions ask for a fact (core/conversation/asks_for_a_fact.py), stood in for.
    monkeypatch.setattr("core.conversation.asks_for_a_fact.asks_for_a_fact",
                        lambda question: True if question.startswith("Who did") else None)
    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return [{"title": "Bam's 83", "url": "https://news.example/bam", "text": "Bam Adebayo scored 83 points."}]

    # The stand-in judge scores these articles 0.75: matched, but below a typical matched pair.
    evidence = asyncio.run(gather_world_evidence("Who did Bam score 83 against?", store=_Corpus(), search=search))
    assert asked == ["Who did Bam score 83 against?"] and evidence.searched == asked
    # A remark that asks nothing is still never searched.
    asyncio.run(gather_world_evidence("My friend Sarah thinks Bam is overrated", store=_Corpus(), search=search))
    assert asked == ["Who did Bam score 83 against?"]


def test_a_kept_search_says_when_it_was_read_and_from_which_page(monkeypatch, tmp_path) -> None:
    """LIVE 2026-10-03: a search she kept came back as "offline copy (web_retained), as of 2026-07-03"."""
    import time

    from core.knowledge.local_corpus import LocalCorpusStore

    monkeypatch.setattr(
        evidence_relevance,
        "assess_evidence_alignments",
        lambda question, passages: [
            evidence_relevance.EvidenceAlignment(True, True, 0.8, 0.5, (), "stand-in") for _ in passages
        ],
    )

    store = LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents([("Kaseya Center", "Kaseya Center is an arena in Miami. It cost $213 million to build.", "wikipedia")])
    store.set_meta("snapshot", "2026-07-03")
    note = (
        "[WebLearning 2026-10-03 23:59:13] Query: how much did the kaseya center cost to build\n"
        "Answer: The Kaseya Center cost $213 million to build. It opened in 1999.\n"
        "Facts:\n- The Kaseya Center cost $213 million.\n"
        "Sources:\n- Kaseya Center - Wikipedia: https://en.wikipedia.org/wiki/Kaseya_Center"
    )
    store.add_retained_document("how much did the kaseya center cost to build", note, artifact_id="a1")
    read_on = time.strftime("%Y-%m-%d", time.localtime())

    evidence = asyncio.run(gather_world_evidence("How much did the Kaseya Center cost to build?", store=store))

    origins = {source.origin.split(",")[0]: source for source in evidence.sources}
    assert origins["offline Wikipedia"].origin == "offline Wikipedia, as of 2026-07-03"
    kept = origins["kept from a web search"]
    assert kept.origin.startswith(f"kept from a web search, read {read_on}")
    assert kept.location == "https://en.wikipedia.org/wiki/Kaseya_Center"
    assert kept.evidence_kind == "retained_search_note"


def test_retained_note_reopens_exact_publication_before_comparison(monkeypatch, tmp_path):
    import time

    from core.conversation.what_the_world_says import WorldEvidence, WorldSource
    from core.knowledge.local_corpus import LocalCorpusStore, PublishedPassage
    from core.utils.readable_text import source_text_digest

    _admit_everything(monkeypatch)
    store = LocalCorpusStore(tmp_path / "corpus.db")
    observed = "The maritime observatory began collecting temperature observations in 1976."
    note = "[WebLearning] Query: maritime observatory\nAnswer: The observatory started in 2026."
    canonical = "https://observatory.example/temperature"
    url = "https://archive.example/temperature"
    digest = source_text_digest(observed)
    assert store.add_retained_document(
        "Maritime Observatory", note, artifact_id="observed-copy",
        publication=PublishedPassage(observed, url, digest, time.time() - 86400, canonical, url + "#summary"),
    )
    evidence = asyncio.run(gather_world_evidence("When did Maritime Observatory start?", store=store))
    [kept] = evidence.sources
    assert (kept.evidence_kind, kept.location, kept.material_digest) == ("retained_article_body", url, digest)
    assert kept.full_text == observed
    assert "2026." not in kept.full_text
    changed = "A 2005 expansion added additional measuring instruments."
    combined = WorldEvidence(sources=[
        kept,
        WorldSource("web", "Current edition", canonical, changed, material_digest=source_text_digest(changed)),
        WorldSource("web", "Own report", "https://third.example/ocean", "An independent measurement.",
                    material_digest=source_text_digest("An independent measurement.")),
    ])
    assert combined.render().count("same publication lineage as source 1") == 1


def test_a_file_path_is_not_searched_for_as_words() -> None:
    """LIVE 2026-10-04: the encyclopedia was searched for "Pong game Users bryan aura-demos pong"."""
    phrases = referent_phrases(f"The Pong game at {HOME}/aura-demos/pong/pong.html is broken.")

    assert phrases == ["Pong game broken"]
    assert referent_phrases("What happened on 9/11?") == ["happened 9 11"]


def test_the_corpus_is_searched_at_the_conversation_lane_deadline() -> None:
    """Every chat turn from 4 October 16:24 UTC spent 7.3 to 8.2 s here and found nothing."""
    from core.knowledge.local_corpus import CONVERSATION_SEARCH_DEADLINE_S

    deadlines: list[float] = []

    class _Timed(_Corpus):
        def search(self, query, limit=5, *, deadline_s=5.0, **shelf):
            deadlines.append(deadline_s)
            return super().search(query, limit)

    asyncio.run(gather_world_evidence("Did Bam score 83?", store=_Timed()))
    assert deadlines and set(deadlines) == {CONVERSATION_SEARCH_DEADLINE_S}


def _kaseya_store(tmp_path, notes: int):
    from core.knowledge.local_corpus import LocalCorpusStore

    store = LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents([(
        "Kaseya Center",
        "The Kaseya Center is an arena in Miami. It opened on December 31, 1999, and the Kaseya Center "
        "was built on Biscayne Bay. " + "The arena hosts concerts and basketball games. " * 30,
        "wikipedia",
    )])
    for number in range(notes):
        store.add_retained_document(
            f"when did the kaseya center open {number}",
            "[WebLearning] Query: when did the kaseya center open\nAnswer: The Kaseya Center opened in 1999.\n"
            "Sources:\n- Kaseya Center: https://en.wikipedia.org/wiki/Kaseya_Center",
            artifact_id=f"a{number}",
        )
    return store


def _admit_everything(monkeypatch):
    monkeypatch.setattr(
        evidence_relevance,
        "assess_evidence_alignments",
        lambda question, passages: [
            evidence_relevance.EvidenceAlignment(True, True, 0.8, 0.5, (), "stand-in") for _ in passages
        ],
    )


def test_kept_notes_do_not_crowd_the_encyclopedia_out(monkeypatch, tmp_path) -> None:
    """LIVE 2026-10-04: two kept notes took both places and the offline article was never read."""
    _admit_everything(monkeypatch)
    store = _kaseya_store(tmp_path, notes=3)

    evidence = asyncio.run(gather_world_evidence("When did the Kaseya Center open?", store=store))

    origins = [source.origin.split(",")[0] for source in evidence.sources]
    assert "offline Wikipedia" in origins and "kept from a web search" in origins


def test_what_this_turn_kept_is_not_read_back_as_another_source(monkeypatch, tmp_path) -> None:
    """LIVE 2026-10-04: a search the turn ran and kept came back from the corpus as a second copy."""
    import time

    _admit_everything(monkeypatch)
    store = _kaseya_store(tmp_path, notes=1)

    evidence = asyncio.run(
        gather_world_evidence("When did the Kaseya Center open?", store=store, read_since=time.time() - 60)
    )

    assert [source.origin.split(",")[0] for source in evidence.sources] == ["offline Wikipedia"]


_OPENING_REPLY = (
    "December 31, 1999. It opened with a Gloria Estefan concert — New Year's Eve as the launch night. "
    "The naming rights history is messier than the opening date: American Airlines Arena first, then "
    "FTX Arena after they bought it for $135 million in 2022 — a deal that lasted barely two months."
)


def test_a_question_about_her_grounds_is_checked_against_the_claim_it_points_at(judge) -> None:
    """LIVE 2026-10-04: "How sure are you about the FTX part?" searched the web for the question itself."""
    from core.conversation.what_the_world_says import claim_asked_about

    question = "How sure are you about the FTX part, and where did that come from?"
    claim = claim_asked_about(question, _OPENING_REPLY, "When did the Kaseya Center open?")
    assert claim == (
        "Kaseya Center open: American Airlines Arena first, then FTX Arena after they bought it for "
        "$135 million in 2022"
    )
    # A range is not a break between claims (LIVE 2026-10-04 the query began "2021), then").
    ranged = "The naming history: American Airlines Arena first (1999–2021), then FTX Arena in 2022 — a short deal."
    assert claim_asked_about(question, ranged, "When did the Kaseya Center open?") == (
        "Kaseya Center open: American Airlines Arena first (1999–2021), then FTX Arena in 2022"
    )
    # Naming nothing puts the whole answer in question.
    assert claim_asked_about("Where did that come from?", _OPENING_REPLY, "When did the Kaseya Center open?") == (
        "When did the Kaseya Center open?"
    )

    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return []

    asyncio.run(gather_world_evidence(
        question, store=_Corpus(), search=search,
        previous_request="When did the Kaseya Center open?", previous_reply=_OPENING_REPLY,
    ))
    assert asked == [claim]


def test_her_grounds_bring_back_the_prior_passage_before_any_fresh_sources() -> None:
    from core.conversation.answer_provenance import provenance_grounding_json, select_prior_delivered_answer
    from core.conversation.what_the_world_says import WorldEvidence, WorldSource, answer_from_earlier_reading

    delivered = _delivered_with_sources(WorldEvidence(sources=[
        WorldSource("web", "Kaseya Center - Wikipedia", "https://en.wikipedia.org/wiki/Kaseya_Center",
                    "FTX acquired the naming rights in 2021; the arena was renamed in January 2023.",
                    full_text="Other material that did not reach the answer as a passage."),
    ]))
    prior = select_prior_delivered_answer([delivered], session_id="session-a")
    assert prior is not None
    this_turn = WorldEvidence(sources=[WorldSource("web", "FTX overview", "https://example.com/ftx", "FTX was an exchange.")])

    assert answer_from_earlier_reading(this_turn, "How sure are you about the FTX part?", prior)
    assert [source.origin for source in this_turn.sources] == [
        "available to the answer being asked about (web)", "web",
    ]
    assert "FTX acquired the naming rights" in this_turn.render()
    assert "Other material" not in this_turn.render()
    assert "FTX acquired the naming rights" not in provenance_grounding_json(prior)
    # A question about what was found still takes them only when the turn found nothing.
    assert not answer_from_earlier_reading(this_turn, "What did you learn?", prior)


def test_the_grammar_reads_a_question_about_her_grounds() -> None:
    from core.language.search_request import asks_about_grounds

    for question in (
        "How sure are you about the FTX part, and where did that come from?",
        "Where did that come from?",
        "What's your source?",
        "How do you know that?",
        "Are you sure about the date?",
    ):
        assert asks_about_grounds(question) is True, question
    for other in ("What is the source of the Nile?", "Where did you grow up?", "Are you sure you want to delete it?"):
        assert asks_about_grounds(other) is not True, other


def test_a_question_asking_her_view_is_not_sent_to_research(judge, monkeypatch) -> None:
    """Bryan, 5 October: an opinion is a subjective view, not a research question."""
    from core.cognition import evidence_relevance as relevance

    monkeypatch.setattr(relevance, "matched_alignment_median", lambda: 0.78)
    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return []

    view = "Which was better, Bam's 83 point game or Kobe's 81 point game?"
    evidence = asyncio.run(gather_world_evidence(view, store=_Corpus(), search=search))
    assert asked == [], "her view went to the web"
    assert {source.title for source in evidence.sources} >= {"Bam Adebayo's 83-point game"}, (
        "what the offline copy holds is still offered"
    )
    # An instruction to look wins over the reading.
    asyncio.run(gather_world_evidence("Look up Bam's 83 point game and tell me what you think", store=_Corpus(), search=search))
    assert asked


def test_the_grammar_reads_a_question_asking_her_view() -> None:
    from core.language.her_view import asks_for_her_view

    for question in (
        "Which was better, Bam's 83 point game or Kobe's 81 point game?",
        "What do you think of the Kaseya Center as an arena?",
        "Who's the greatest Miami Heat player ever?",
        "What's your take on LeBron leaving Miami?",
        "Is Bam overrated?",
    ):
        assert asks_for_her_view(question) is True, question
    for question in ("When did the Kaseya Center open?", "Which is bigger, Texas or Alaska?", "Who won the game last night?"):
        assert asks_for_her_view(question) is not True, question


def test_a_question_that_says_he_reads_whom_the_last_turn_named(monkeypatch) -> None:
    """Live 17 October: "How many MVP awards did he win?" after a turn about Karl Malone read nothing."""
    malone = "Karl Malone played 18 seasons.\\n\\nHe collected two regular-season MVP Awards."

    class Shelf(_Corpus):
        docs = {1: ("Karl Malone", malone), 2: ("MVP award", "An MVP award is given to the best player.")}

    def assess(question, passages):
        return [evidence_relevance.EvidenceAlignment(
            "Malone" in question and "Malone" in passage, True, 0.75 if "Malone" in question and "Malone" in passage
            else 0.3, 0.5, (), "stand-in") for passage in passages]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", assess)
    asked = "How many MVP awards did he win?"
    before = "Karl Malone was one of the best power forwards ever."
    evidence = asyncio.run(gather_world_evidence(asked, previous_request=before, store=Shelf()))
    assert [source.title for source in evidence.sources] == ["Karl Malone"]
    assert "two regular-season MVP Awards" in evidence.render()
    # Without the turn before, nobody is named and nothing is read.
    assert asyncio.run(gather_world_evidence(asked, store=Shelf())).sources == []


def test_a_question_about_now_reads_the_pages_it_found_as_her_browser_shows_them(monkeypatch) -> None:
    """LIVE 12 November 2026: "Can you look up what the weather is in Paris right now?" found Weather.com and four
    more, and what reached her was each page's shell, no temperature in any; Bryan: she should be able to pull them."""

    def assess(question, passages):
        return [evidence_relevance.EvidenceAlignment(True, True, 0.8, 0.5, (), "stand-in") for _ in passages]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", assess)
    shell = "Paris Weather | Forecasts | Radar | News | Sign in | Get Premium | Paris weather today and tonight."
    shown = "Paris Weather · Paris, France\nAs of 12:52 AM GMT+1\nNow · 46° · Fair · Feels Like · 40° · High · 54°"

    async def search(query):
        return [{"url": "https://weather.com/fr/city/paris/today", "title": "Paris weather", "text": shell}]

    async def render(url):
        return {"url": url, "title": "Paris Weather", "text": shown}

    evidence = asyncio.run(gather_world_evidence("look up the weather in Paris right now", store=_Corpus(),
                                                 search=search, render=render))
    assert any("46°" in source.text for source in evidence.sources)
    unrendered = asyncio.run(gather_world_evidence("look up the weather in Paris right now", store=_Corpus(),
                                                   search=search))
    assert not any("46°" in source.text for source in unrendered.sources)


def test_a_page_of_readings_keeps_its_labels_beside_their_values() -> None:
    """Her browser's cleaner drops lines under 18 characters; "Now", "46°", "Fair" are such lines."""
    from core.capabilities.what_a_page_shows import _as_rows

    rows = _as_rows("Paris Weather\nAs of 12:52 AM GMT+1\nNow\n46°\nFair\nFeels Like\n40°\nToday's outlook is clear and cold.")
    assert "Now · 46° · Fair · Feels Like · 40°" in rows
    assert rows.endswith("Today's outlook is clear and cold.")


def test_a_question_about_now_is_searched_even_when_a_stored_copy_has_the_thing(judge) -> None:
    """LIVE 12 November 2026: "What's the score of the latest Lakers game?" was answered from a stored page with a game
    from 6 October; her offline corpus had the thing, so nothing was searched."""
    searched = []

    async def search(query):
        searched.append(query)
        return []

    asyncio.run(gather_world_evidence("Bam's 83 point game: what is the latest on it?", store=_Corpus(), search=search,
                                      outside_wanted=True))
    assert searched == [], "a stored copy answers what is not asked about as it is now"
    asyncio.run(gather_world_evidence("Bam's 83 point game: what is the latest on it?", store=_Corpus(), search=search,
                                      outside_wanted=True, now_wanted=True))
    assert searched, "something as it is now is looked up, whatever a dated copy holds"


def test_a_question_about_her_own_evening_is_not_a_question_about_the_world_now() -> None:
    """LIVE 13 November 2026: "What have you been up to this evening?" was searched on the web for "this evening", and
    wikiHow's page on answering the phrase reached her as evidence (7.5 s of a 45.8 s turn)."""
    from core.conversation.asks_about_the_world import is_about_her
    from core.search.research_pipeline import _query_is_current

    for hers in ("What have you been up to this evening?", "How are you feeling today?", "What did you do yesterday?",
                 "How was your day today?"):
        assert _query_is_current(hers) and is_about_her(hers), hers
    for the_worlds in ("What is the weather today?", "Who won the election yesterday?",
                       "Do you know who won the election yesterday?", "What's the score of the latest Lakers game?"):
        assert _query_is_current(the_worlds) and not is_about_her(the_worlds), the_worlds


def test_the_route_asks_whether_a_present_question_is_about_her() -> None:
    from interface.routes.chat_desktop_evidence import _about_the_world_now

    for hers in ("What have you been up to this evening?", "How was your day today?"):
        assert not _about_the_world_now(hers, seeks_the_world=False), hers
    assert not _about_the_world_now("create a small HTML page at artifacts/live_runtime/now.html", False)


@pytest.fixture
def before_her_encoder_is_warm(monkeypatch):
    """What is read by its words, which is so until her encoder is loaded. Another test can have loaded it: on 30 November
    2026 "Any news today?" was one of these in a run of this file alone and was not in a run of 8,325. With her encoder
    it is not one either, which is a defect of hers (docs/AURA_1_0_MASTER_TODO.md, F23)."""
    monkeypatch.setattr(evidence_relevance, "semantic_routing_ready", lambda: False)


def test_a_word_about_time_in_a_remark_is_not_a_question_about_the_world_now(before_her_encoder_is_warm) -> None:
    """LIVE 15 November 2026: "I slept badly last night, maybe four hours." was searched for as something current.

    A Reddit thread on insomnia was served in her place. A remark asks nothing; the time word counts only where the
    turn seeks the world, in a clause that asks or by the outside-evidence reading (here given as measured live).
    """
    from interface.routes.chat_desktop_evidence import _about_the_world_now

    for remark in ("I slept badly last night, maybe four hours.", "I'm tired today.",
                   "We watched a movie last night.", "My sister is visiting this weekend."):
        assert not _about_the_world_now(remark, seeks_the_world=False), remark
    for asked in ("Who won the game tonight?", "Any news today?", "Is it raining in London right now?",
                  "What happened in the election last night?"):
        assert _about_the_world_now(asked, seeks_the_world=False), asked
    for sought in ("Search for the current price of bitcoin", "latest iPhone release date"):
        assert _about_the_world_now(sought, seeks_the_world=True), sought


def test_a_question_her_own_readings_answer_is_not_about_the_world_now(before_her_encoder_is_warm) -> None:
    """LIVE 15 November 2026, 22:22: "What is on my screen right now?" was searched on the web as something current.

    A Microsoft page on its "Click to Do" feature went beside her turn, and her draft said she had read a window
    labelled "Reading". The screen, the clipboard and the clock are hers to read; the world's questions stay current,
    and her local reference corpus does not stand for the world ("what is the current price of bitcoin?").
    """
    from interface.routes.chat_desktop_evidence import _about_the_world_now

    for hers in ("What is on my screen right now?", "what's on my clipboard right now?",
                 "which app is in front right now?", "what time is it right now?"):
        assert not _about_the_world_now(hers, seeks_the_world=False), hers
    for asked in ("Is it raining in London right now?", "Who won the game tonight?", "Any news today?",
                  "what is the current price of bitcoin?", "What's the weather in Paris right now?"):
        assert _about_the_world_now(asked, seeks_the_world=False), asked



def test_a_question_asking_her_to_work_something_out_is_not_searched(judge, monkeypatch) -> None:
    """LIVE 22 November 2026, typed into her window: a question asking her to design something general from her chess
    play named Stockfish and opened its last sentence "What would", and was searched on the web whole. Two pages came
    back, "Essay Flagged as AI But You Wrote It?" and "AI Excuse Generator", and went into her prompt as sources. Only a
    question her encoder reads as asking for a fact about something named is looked up when the offline copy falls
    short (core/conversation/asks_for_a_fact.py)."""
    from core.cognition import evidence_relevance as relevance

    monkeypatch.setattr(relevance, "matched_alignment_median", lambda: 0.78)
    asked: list[str] = []

    async def search(query):
        asked.append(query)
        return []

    design = ("Bam, I think we can work with this! I want this kind of reasoning to apply in any context, with beating "
              "Stockfish as a proof of concept on the way. What would that look like?")
    for reading in (False, None):  # read as her own working-out, or not placed by the reading
        monkeypatch.setattr("core.conversation.asks_for_a_fact.asks_for_a_fact", lambda question, r=reading: r)
        asyncio.run(gather_world_evidence(design, store=_Corpus(), search=search))
    assert asked == [], "a question asking her to work something out went to the web"


def test_search_keeps_observed_revisions_and_does_not_promote_snippets(judge):
    from core.conversation.answer_provenance import select_prior_delivered_answer
    from core.conversation.what_the_world_says import WorldEvidence, answer_from_earlier_reading
    from core.utils.readable_text import source_text_digest
    from interface.routes.chat_desktop_evidence import _pages_from_search

    requested = "https://en.example/season"
    resolved = "https://www.example/records/season"
    canonical = "https://www.example/season"

    def article(passage, url, *, text=BAM, requested_url=requested):
        digest = source_text_digest(text)
        return {
            "url": requested_url, "title": "Bam's season", "resolved_url": url, "text": passage,
            "evidence_kind": "article_body", "fetched": True, "fetched_at": 123.0,
            "document_sha256": digest, "material_digest": digest, "canonical_url": canonical,
            "publisher_date": "2026-03-11T14:00:00+00:00",
        }

    newer = "Bam Adebayo's record was verified on 11 March 2026."
    snippet = "Bam Adebayo broke a scoring record in 2026."
    rows = [
        article(BAM.split("\n")[0], resolved),
        article("He was in his ninth season.", resolved),
        article(BAM, "https://mirror.example/season", requested_url="https://mirror.example/season"),
        article(newer, resolved, text=newer),
        {**article(snippet, "https://provider.example/title", requested_url="https://provider.example/title"),
         "fetched_at": None},
    ]
    pages = _pages_from_search({"chunks": rows})
    assert len(pages) == 4
    assert pages[0]["text"].endswith("He was in his ninth season.")
    assert pages[-1]["evidence_kind"] == "search_snippet"
    assert pages[-1]["snippet"] == snippet and "material_digest" not in pages[-1]

    async def search(query):
        return pages

    evidence = asyncio.run(gather_world_evidence(
        "Look up Bam Adebayo's scoring record", store=_Corpus(), search=search,
    ))
    assert [source.evidence_kind for source in evidence.sources].count("article_body") == 2
    archived, revised, hit = [source for source in evidence.sources if source.evidence_kind]
    assert (archived.location, archived.requested_url, archived.canonical_url) == (resolved, requested, canonical)
    assert archived.material_digest == source_text_digest(BAM)
    assert revised.material_digest == source_text_digest(newer)
    assert all("mirror.example" not in source.location for source in evidence.sources)
    assert hit.evidence_kind == "search_snippet" and not hit.full_text and hit.location not in evidence.read
    assert "web search snippet" in evidence.render()
    assert "same publication lineage as source" in evidence.render()

    delivered = _delivered_with_sources(WorldEvidence(sources=[archived, hit]))
    prior = select_prior_delivered_answer([delivered], session_id="session-a")
    assert prior is not None
    recovered = WorldEvidence()
    assert answer_from_earlier_reading(recovered, "What did you learn?", prior)
    assert [source.evidence_kind for source in recovered.sources] == ["article_body", "search_snippet"]
    assert recovered.sources[0].canonical_url == canonical
    assert recovered.sources[0].material_digest == archived.material_digest
    assert recovered.sources[0].publisher_date == "2026-03-11T14:00:00+00:00"


def test_offline_search_fallback_keeps_the_library_witness(judge):
    from core.utils.readable_text import source_text_digest
    from interface.routes.chat_desktop_evidence import _pages_from_search

    snapshot = {
        "title": "Bam's season", "snippet": BAM, "source": "wikipedia", "provenance": "local_corpus",
        "doc_id": 123, "document_digest": source_text_digest(BAM),
    }

    async def search(query):
        return _pages_from_search({"results": [snapshot]})

    async def render(_url):
        pytest.fail("A local corpus excerpt is not a candidate for a web fetch")

    evidence = asyncio.run(gather_world_evidence(
        "Look up Bam Adebayo's scoring record", store=_Corpus(), search=search, render=render,
    ))
    offline = next(source for source in evidence.sources if source.location == "library:document/123")
    assert offline.origin == "offline reference snapshot"
    assert offline.material_digest == snapshot["document_digest"]
    assert not evidence.read


@pytest.mark.asyncio
async def test_one_search_deadline_does_not_discard_another_completed_read(monkeypatch, judge):
    from types import SimpleNamespace

    from core.conversation import what_the_world_says as world

    evidence = world.WorldEvidence()
    fast, slow = "Bam Adebayo's record", "Kobe Bryant's record"
    monkeypatch.setattr("core.language.search_request.read_search_request", lambda *_args: SimpleNamespace(
        about_the_world=True, query=f"{fast} and {slow}", decided_by="instruction",
    ))
    monkeypatch.setattr(world, "searches_for", lambda _request: [fast, slow])
    slower_started = asyncio.Event()
    slower_closed = asyncio.Event()

    async def search(query):
        if query == fast:
            return [{"url": "https://example.org/miami", "title": fast, "text": BAM, "evidence_kind": "article_body"}]
        slower_started.set()
        try:
            await asyncio.Future()
        finally:
            slower_closed.set()

    task = asyncio.create_task(gather_world_evidence(
        "Look up both records", store=_Corpus(), search=search, progress=evidence,
    ))
    try:
        async with asyncio.timeout(5):
            await slower_started.wait()
            while not any(source.location == "https://example.org/miami" for source in evidence.sources):
                await asyncio.sleep(0.005)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert slower_closed.is_set()
    assert "scored 83 points" in evidence.render()
    assert evidence.searched == [fast, slow]
    assert evidence.read == ["https://example.org/miami"]


@pytest.mark.asyncio
async def test_fetched_search_results_survive_a_stalled_browser_refresh(monkeypatch, judge):
    from types import SimpleNamespace

    from core.conversation import what_the_world_says as world

    first, second = "https://example.org/miami", "https://example.org/la"
    evidence = world.WorldEvidence()
    browser_started = asyncio.Event()
    browser_closed = asyncio.Event()
    monkeypatch.setattr("core.language.search_request.read_search_request", lambda *_: SimpleNamespace(
        about_the_world=True, query="Bam and Kobe", decided_by="instruction",
    ))
    monkeypatch.setattr(world, "searches_for", lambda _: ["Bam", "Kobe"])

    async def search(query):
        if query == "Bam":
            return [{"url": first, "title": query, "text": BAM, "evidence_kind": "article_body"}]
        await browser_started.wait()
        return [{"url": second, "title": query, "text": KOBE, "evidence_kind": "article_body"}]

    async def render(url):
        assert url == first
        browser_started.set()
        try:
            await asyncio.Future()
        finally:
            browser_closed.set()

    task = asyncio.create_task(world.gather_world_evidence(
        "Look up both records", store=_Corpus(), search=search, render=render, progress=evidence,
    ))
    try:
        async with asyncio.timeout(5):
            await browser_started.wait()
            while not {first, second} <= {source.location for source in evidence.sources}:
                await asyncio.sleep(0.005)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert browser_closed.is_set()
    assert evidence.read == [first, second]
    assert "scored 83 points" in evidence.render() and "scored 81 points" in evidence.render()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_first", [False, True])
async def test_supplied_documents_publish_completed_reads_before_siblings_finish(judge, finish_first):
    from core.conversation import what_the_world_says as world

    first, second = "https://example.org/primary", "https://example.org/supplement"
    evidence = world.WorldEvidence()
    first_started, first_may_finish, first_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def fetch(address):
        if address == first:
            first_started.set()
            try:
                await first_may_finish.wait()
            finally:
                first_closed.set()
        return {
            "ok": True,
            "text": BAM if address == second else "The original record states where and when the game was played.",
            "evidence_kind": "article_body",
        }

    pending = asyncio.create_task(gather_world_evidence(
        f"Compare {first} and {second}.", store=_Corpus(), fetch=fetch, progress=evidence,
    ))
    try:
        async with asyncio.timeout(5):
            await first_started.wait()
            while not evidence.read:
                await asyncio.sleep(0.005)
            assert evidence.read == [second]
            assert evidence.sources[0].location == second
            if finish_first:
                first_may_finish.set()
                await pending
                assert evidence.read == [first, second]
                assert [source.location for source in evidence.sources[:2]] == [first, second]
    finally:
        if not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    assert first_closed.is_set()
    assert not evidence.unreadable


@pytest.mark.asyncio
async def test_an_ordinary_topic_can_reach_exact_local_titles_without_egress(monkeypatch):
    from core.conversation.what_the_world_says import inferred_public_query

    class PublicShelf(_Corpus):
        docs = {
            1: ("Black hole", "The first black hole image was supplied by the Event Horizon Telescope in 2019."),
            2: ("Solar sail", "A solar sail gains momentum when sunlight reflects from its surface."),
            3: ("Account settings", "Private material from another conversation."),
        }

        def by_title(self, title, **_):
            self.queries.append(title)
            return super().by_title(title)

    def relevant(question, passages):
        return [evidence_relevance.EvidenceAlignment(True, True, 0.9, 0.5, (), "stand-in") for _ in passages]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", relevant)
    corpus = PublicShelf()
    for question, title in (
        ("Can you tell me how we took a picture of the first black hole", "Black hole"),
        ("How does a solar sail work?", "Solar sail"),
    ):
        evidence = await gather_world_evidence(question, store=corpus)
        source, = evidence.sources
        assert source.title == title and source.location.startswith("https://en.wikipedia.org/wiki/")
        assert source.evidence_kind == "offline_reference_snapshot"
        assert not evidence.searched and not evidence.read
    private = "What is under my account settings?"
    assert not (await gather_world_evidence(private, store=corpus)).sources
    assert inferred_public_query("Can you tell me how we took a picture of the first black hole") == ""
    assert "Account settings" not in corpus.queries
