"""What a search gives back is about what was asked: an engine that answers about something else is passed over, and where
all that was found is about something else there is no answer (core/search/how_near.py). An engine that does not answer is
left alone a while."""
from __future__ import annotations

import threading

import pytest

from core.cognition.evidence_relevance import EvidenceAlignment
from core.search import engines_in_her_browser, how_near, research_pipeline
from core.search.research_pipeline import ResearchSearchPipeline, SearchArtifactStore, SearchHit, SearchPage
from core.skills.grounded_search import GroundedSearchSkill
from core.skills.web_search import EnhancedWebSearchSkill

ASKED = "the rules of cribbage"
MAIL = ("Manage email messages by using rules in Outlook", "https://mail.example/rules",
        "The rules of your inbox: the rules move messages, and the rules of each folder are yours to set.")
GAME = ("Cribbage", "https://cards.example/cribbage",
        "Cribbage is played to 121 points, with a crib that belongs to the dealer and pegging as cards are laid.")


def measured(monkeypatch):
    """Her measure, set: what speaks of the game is near, and what speaks of mail is not. Where it was asked is kept."""
    threads = []

    def near(_asked, found):
        threads.append(threading.get_ident())
        scores = [0.8 if "crib" in one.casefold() else 0.2 for one in found]
        return [EvidenceAlignment(score >= 0.5, True, score, 0.5, (), "") for score in scores]

    monkeypatch.setattr(how_near, "_how_near", near)
    return threads


@pytest.fixture
def read(monkeypatch):
    return measured(monkeypatch)


def pipeline(tmp_path, monkeypatch, *found):
    """A search that finds these and opens every one of them it is given to open."""
    pipe = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "kept.jsonl"))

    async def candidates(_queries, **_more):
        return [SearchHit(title, url, text[:60], "engine", place) for place, (title, url, text) in enumerate(found, 1)]

    async def pages(hits, *, deep, current=False, completed=None):
        return [SearchPage(url, title, text, position=place) for place, (title, url, text) in enumerate(found, 1)
                if url in {hit.url for hit in hits}]

    monkeypatch.setattr(pipe, "_search_candidates", candidates)
    monkeypatch.setattr(pipe, "_fetch_pages", pages)
    return pipe


async def test_what_is_all_about_something_else_is_no_answer(tmp_path, monkeypatch, read):
    came = await pipeline(tmp_path, monkeypatch, MAIL).search(ASKED, retain=False)
    assert came["ok"] is False and ASKED in came["error"] and not came.get("answer")
    came = await pipeline(tmp_path, monkeypatch, MAIL, GAME).search(ASKED, retain=False)
    assert came["ok"] and "121 points" in came["answer"]
    # Her encoder is not read on the loop the search runs on.
    assert read and threading.get_ident() not in read


async def test_where_nothing_can_be_measured_nothing_is_turned_away(tmp_path, monkeypatch):
    monkeypatch.setattr(how_near, "_how_near", lambda *_: None)
    assert (await pipeline(tmp_path, monkeypatch, MAIL).search(ASKED, retain=False))["ok"]
    assert how_near.what_is_about(ASKED, ["one", "two"]) == [0, 1]


async def test_an_answer_kept_from_an_engine_that_answered_something_else_is_not_given_again(tmp_path, monkeypatch):
    with monkeypatch.context() as before:
        before.setattr(how_near, "_how_near", lambda *_: None)
        assert (await pipeline(tmp_path, before, MAIL).search(ASKED, retain=True))["ok"]
        again = await pipeline(tmp_path, before).search(ASKED)
        assert again["ok"] and "inbox" in again["answer"]
    measured(monkeypatch)
    came = await pipeline(tmp_path, monkeypatch, GAME).search(ASKED, retain=False)
    assert "121 points" in came["answer"] and "inbox" not in came["answer"]


@pytest.mark.parametrize("skill", [EnhancedWebSearchSkill, GroundedSearchSkill])
async def test_her_library_answers_where_the_web_is_about_something_else(tmp_path, monkeypatch, read, skill):
    from types import SimpleNamespace

    def kept(title, text):
        return SimpleNamespace(title=title, snippet=text, source_result=lambda: {"title": title, "snippet": text, "source": "library"})

    class Library:
        holds = [kept("Rules of Golf", "The rules of golf are set by two bodies."), kept("Cribbage", GAME[2])]

        def has_documents(self):
            return True

        def search(self, *_args, **_more):
            return self.holds

    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", Library)
    one = skill()
    one.pipeline = pipeline(tmp_path, monkeypatch, MAIL)
    came = await one.execute({"query": ASKED}, {})
    assert came["ok"] and [item["title"] for item in came["results"]] == ["Cribbage"] and "121 points" in came["answer"]
    Library.holds = Library.holds[:1]
    assert (await one.execute({"query": ASKED}, {}))["ok"] is False


def feed(*found):
    """What an engine answers a fetch with."""
    rows = "".join(f"<item><title>{title}</title><link>{url}</link><description>{text}</description></item>" for title, url, text in found)
    return {"ok": True, "content": f"<rss><channel>{rows}</channel></rss>".encode()}


async def searched(tmp_path, monkeypatch, *given):
    """What is found where Bing gives this and no other engine answers a fetch, with the sites asked."""
    sites = []

    class Gateway:
        def request(self, _method, url, **_more):
            sites.append(url.split("?")[0].split("//")[1])
            return feed(*given) if "format=rss" in url else {"ok": False, "error": "timed out"}

    async def browser(query, at_most, hit, *, recent_days=0):
        return [hit(title=GAME[0], url=GAME[1], snippet=GAME[2], source_engine="her_browser", position=1)]

    monkeypatch.setattr(research_pipeline, "get_network_gateway", Gateway)
    monkeypatch.setattr(engines_in_her_browser, "hits_in_her_browser", browser)
    pipe = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "kept.jsonl"))
    return await pipe._search_candidates([ASKED], num_results=5, allow_cached=False), sites


async def test_an_engine_whose_results_are_about_something_else_is_passed_over_for_the_next(tmp_path, monkeypatch, read):
    found, _sites = await searched(tmp_path, monkeypatch, MAIL, ("Rule", "https://words.example/rule", "The rules of a word."))
    assert [hit.url for hit in found] == [GAME[1]]


async def test_an_engine_whose_results_are_about_it_is_taken(tmp_path, monkeypatch, read):
    found, _sites = await searched(tmp_path, monkeypatch, GAME, MAIL, ("Crib", "https://cards.example/crib", "The crib in cribbage."))
    assert {hit.source_engine for hit in found} == {"bing_rss"} and len(found) == 3


async def test_an_engine_that_does_not_answer_is_not_waited_for_again_at_once(tmp_path, monkeypatch, read):
    _found, first = await searched(tmp_path, monkeypatch, MAIL)
    # Its other address is the same engine, and one silence is enough to know.
    assert sum("duckduckgo" in site for site in first) == 1
    _found, then = await searched(tmp_path, monkeypatch, MAIL)
    assert not any("duckduckgo" in site for site in then)


def test_it_is_left_twice_as_long_each_time_and_asked_again_after(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(engines_in_her_browser.time, "monotonic", lambda: now[0])
    site, waits = "https://html.engine.example/?q=", []
    for _ in range(9):
        engines_in_her_browser.whether_it_answered(site, False)
        began = now[0]
        while engines_in_her_browser.left_alone("https://lite.engine.example/?q="):
            now[0] += 30
        waits.append(now[0] - began)
    assert waits[:3] == [60, 120, 240] and waits[-1] == waits[-2] == 3600
    engines_in_her_browser.whether_it_answered(site, True)
    assert not engines_in_her_browser.left_alone(site)
    engines_in_her_browser.whether_it_answered(site, False)
    now[0] += 60
    assert not engines_in_her_browser.left_alone(site)


async def test_what_is_asked_about_this_week_is_not_left_to_one_engine():
    asked = []

    class Page:
        async def wait_for_timeout(self, _ms):
            return None

        async def evaluate(self, _script):
            return []

    class Browser:
        page = Page()

        async def ensure_ready(self):
            return True

        async def browse(self, url):
            asked.append(url)
            return True

    await engines_in_her_browser.search_in_her_browser(["tides"], browser=Browser(), recent_days=7)
    assert ["startpage.com" in url for url in asked] == [True, False]
    assert asked[0].endswith("&with_date=w") and asked[1].endswith("&df=w")
    asked.clear()
    engines_in_her_browser.whether_it_answered("https://html.duckduckgo.com/html/?q=", False)
    await engines_in_her_browser.search_in_her_browser(["tides"], browser=Browser(), recent_days=1)
    assert len(asked) == 1 and asked[0].endswith("&with_date=d")


@pytest.mark.parametrize("asked, titles, elsewhere", [
    ("the theremin", ["How to use the PC Health Check app", "Azure network security", "Gaming forum"], True),
    ("the theremin", ["Theremin", "How the theremin is played", "Gaming forum"], False),
    ("who invented it", [], False),
])
def test_before_her_encoder_is_in_a_short_question_is_held_to_the_words_it_has(monkeypatch, asked, titles, elsewhere):
    from types import SimpleNamespace

    from core.search import engines_in_her_browser as engines

    monkeypatch.setattr(engines, "mostly_about_something_else", lambda asked, found: None)
    hits = [SimpleNamespace(title=title, snippet="", url="https://example.com/") for title in titles]
    said = {"the", "who", "it", "to", "how", "is"}
    assert engines.are_decoys(asked, hits, lambda text: {w for w in text.lower().split() if w not in said}) is elsewhere
