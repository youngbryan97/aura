"""A dated publisher listing can identify a document opened in the same search."""

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from hashlib import sha256

import pytest

from core.search.inquiry_evidence import observed_inquiry_entries
from core.search.research_pipeline import ResearchSearchPipeline, SearchArtifactStore, SearchHit, SearchPage
from core.search.what_a_page_says_of_itself import DatedPublication

ROOT = "https://publisher.example/"
ARTICLE = ROOT + "survey"
BODY = "Survey observers saw 32 boats in the harbour." * 9


@pytest.mark.asyncio
@pytest.mark.parametrize("from_feed", (True, False))
async def test_dated_listing_identifies_an_already_fetched_document(tmp_path, monkeypatch, from_feed):
    from core.search import research_pipeline
    from core.search.gathered_sources import gathering_sources, take_gathered

    when = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=3)
    listing = DatedPublication("Harbour survey", ARTICLE, when)
    feed = ROOT + "feed.xml"
    article = SearchPage(ARTICLE, "Harbour survey", BODY, resolved_url=ARTICLE)
    index = SearchPage(ROOT, "Harbour publications", "Survey records", resolved_url=ROOT,
                       publication_collection=True, publications=() if from_feed else (listing,),
                       publication_feed=feed if from_feed else "")
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "search.jsonl"))
    calls = []

    async def candidates(*_args, **_kwargs):
        return [SearchHit(p.title, p.url) for p in (article, index)]

    async def fetch(hits, **_kwargs):
        calls.extend(hit.url for hit in hits)
        return [article, index]

    async def read_feed(url, **kwargs):
        assert from_feed and url == feed and kwargs["follow_redirects"] is False
        xml = (f"<rss><channel><item><link>{ARTICLE}</link><title>Harbour survey</title>"
               f"<pubDate>{format_datetime(when)}</pubDate></item></channel></rss>")
        return {"ok": True, "url": feed, "content": xml.encode()}

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    monkeypatch.setattr(pipeline, "_fetch_pages", fetch)
    monkeypatch.setattr(pipeline, "_fetch_public_resource", read_feed)
    monkeypatch.setattr(research_pipeline, "nothing_about", lambda *_: False)
    with gathering_sources():
        result = await pipeline.search("harbour survey", num_results=2, force_refresh=True, retain=False,
                                       context={"recent_days": 7, "evidence_only": True, "read_result_pages": True})
        entries = observed_inquiry_entries(result, "public_web", 2, publication_days=7)
        assert len(entries) == 1
        assert entries[0].url == ARTICLE and entries[0].publisher_date == when.isoformat()
        assert entries[0].digest == sha256(BODY.encode()).hexdigest()
        assert set(calls) == {ARTICLE, ROOT} and len(calls) == 2
        assert result["reading_coverage"]["attempted"] == result["reading_coverage"]["opened"] == 2
        for group in (result["observed_documents"], result["chunks"], [s.document for s in take_gathered().sources]):
            witness = next(row for row in group if row["url"] == ARTICLE)
            assert witness["publisher_date"] == when.isoformat()
            assert witness["listed_on"] == (feed if from_feed else ROOT)
            assert witness["document_sha256"] == entries[0].digest
        assert article.publisher_date == ""


def test_a_listing_needs_one_uncontested_address_and_a_read_body():
    from dataclasses import replace

    from core.search.publication_listings import PublicationListings

    now = datetime.now(UTC)
    when = now - timedelta(hours=1)
    entry = DatedPublication("Report", ARTICLE, when)
    article = SearchPage(ARTICLE, "Report", BODY, resolved_url=ARTICLE)
    index = SearchPage(ROOT, "Index", "Index", resolved_url=ROOT, publication_collection=True, publications=(entry,))
    listings = PublicationListings([article, index], [], 7)
    assert not listings.unread()
    assert listings.match(article).listed_on == ROOT
    for changed in (
        replace(article, resolved_url=ARTICLE + "/other"), replace(article, resolved_url=""),
        replace(article, publication_collection=True), replace(article, text="  "),
        replace(article, publisher_date="unknown"), replace(article, publisher_date=(now - timedelta(days=8)).isoformat()),
        replace(article, publisher_date=(now + timedelta(days=1)).isoformat()),
    ):
        assert listings.match(changed) is None
    for alternative in (when.replace(tzinfo=None), when + timedelta(minutes=1), now - timedelta(days=9)):
        disagreement = replace(index, url=ROOT + "else", resolved_url=ROOT + "else",
                               publications=(replace(entry, published_at=alternative),))
        for pages in ([disagreement, index], [index, disagreement]):
            ambiguous = PublicationListings(pages, [], 7)
            assert ambiguous.match(article) is None and not ambiguous.unread()
    for source in ("https://another.example/", "https://publisher.example:9443/", "https://user@publisher.example/"):
        foreign = PublicationListings([replace(index, url=source, resolved_url=source)], [], 7)
        assert foreign.match(article) is None and not foreign.unread()


@pytest.mark.asyncio
async def test_a_spent_budget_can_reconcile_pages_without_additional_io(tmp_path):
    when = datetime.now(UTC) - timedelta(hours=2)
    article = SearchPage(ARTICLE, "Report", BODY, resolved_url=ARTICLE)
    index = SearchPage(ROOT, "Index", "Issue", resolved_url=ROOT, publication_collection=True,
                       publication_feed=ROOT + "feed", publications=(DatedPublication("Report", ARTICLE, when),))
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    attempts, readings, expired = await pipeline._read_listed_publications(
        "harbour", [index, article], [], days=7, limit=1, deadline=0.0,
    )
    assert expired and not attempts
    assert readings[1].publisher_date == when.isoformat() and readings[1].text == BODY
