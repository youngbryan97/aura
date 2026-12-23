"""Local reference-knowledge substrate — offline corpus behind FTS5.

Pins: ranked retrieval with provenance, FTS-injection safety, honest
misses on empty/absent corpora, wikitext cleaning, bounded resumable
ingest accounting, and the REFERENCE lane in intentional retrieval.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from core.knowledge.local_corpus import LocalCorpusStore


def _seeded_store(tmp_path: Path) -> LocalCorpusStore:
    store = LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents([
        (
            "Photosynthesis",
            "Photosynthesis is the process by which green plants convert "
            "light energy into chemical energy, producing oxygen from "
            "carbon dioxide and water in their chloroplasts.",
            "wikipedia",
        ),
        (
            "Chlorophyll",
            "Chlorophyll is the green pigment in chloroplasts that absorbs "
            "light for photosynthesis, most strongly in the blue and red "
            "portions of the electromagnetic spectrum.",
            "wikipedia",
        ),
        (
            "Apollo 11",
            "Apollo 11 was the American spaceflight that first landed "
            "humans on the Moon in July 1969, commanded by Neil Armstrong.",
            "wikipedia",
        ),
    ])
    return store


class TestLocalCorpusStore:
    def test_sampled_openings_preserve_duplicates_order_and_gaps(self, tmp_path, monkeypatch):
        store = _seeded_store(tmp_path)
        ids = [3, 100, 2, 3, 1]
        expected = [(hit.doc_id, hit.title, store.body(hit.doc_id, max_chars=12))
                    for hit in store.documents(ids)]
        connect = store._connect_ro
        opened = []

        def counted_connection():
            conn = connect()
            opened.append(conn)
            return conn

        monkeypatch.setattr(store, "_connect_ro", counted_connection)
        hits = store.documents(ids, passage_chars=12)
        assert len(opened) == 1
        assert [hit.doc_id for hit in hits] == [3, 2, 3, 1]
        assert [(hit.doc_id, hit.title, hit.snippet) for hit in hits] == expected

    def test_title_families_and_openings_use_one_catalog_snapshot(self, tmp_path, monkeypatch):
        store = _seeded_store(tmp_path)
        store.add_documents([("Chlorophyll (book)", "A book about plant life.", "books")])
        assert store.index_titles()
        names = ("chlorophyll", " Apollo  11 ", "missing subject")
        expected = {
            name: [(hit.doc_id, hit.title, hit.source, store.body(hit.doc_id, max_chars=16))
                   for hit in store.titled(name)] for name in names
        }
        connect = store._connect_ro
        opened = []

        def counted_connection():
            conn = connect()
            opened.append(conn)
            return conn

        monkeypatch.setattr(store, "_connect_ro", counted_connection)

        result = store.titled_many(names, passage_chars=16)

        assert len(opened) == 1
        assert len(result["chlorophyll"]) == 2
        assert {name: [(hit.doc_id, hit.title, hit.source, hit.snippet) for hit in result[name]]
                for name in names} == expected

    def test_search_returns_ranked_hits_with_provenance(self, tmp_path):
        store = _seeded_store(tmp_path)
        hits = store.search("green pigment light absorption", limit=2)
        assert hits, "seeded corpus must answer a topical query"
        assert hits[0].title == "Chlorophyll"
        assert hits[0].source == "wikipedia"
        assert "pigment" in hits[0].snippet.lower()
        payload = hits[0].to_memory_dict()
        assert payload["metadata"]["provenance"] == "local_corpus"
        assert payload["metadata"]["store"] == "reference"

    def test_ranked_reads_pin_bm25_with_filters_before_the_limit(self, tmp_path):
        store = _seeded_store(tmp_path)
        store.add_documents([("Plant life", "Photosynthesis repeats. Photosynthesis.", "books")])
        with store._connect_rw() as conn:
            conn.execute("INSERT INTO docs_fts(docs_fts, rank) VALUES ('rank', 'bm25(0.0, 0.0)')")
        with store._connect_ro() as conn:
            expected = conn.execute(
                "SELECT f.rowid, bm25(docs_fts) FROM docs_fts AS f "
                "JOIN docs AS d ON d.id = f.rowid "
                "WHERE docs_fts MATCH 'photosynthesis' AND d.source = 'wikipedia' "
                "ORDER BY bm25(docs_fts) LIMIT 1"
            ).fetchone()
        [found] = store.search("photosynthesis", limit=1, source="wikipedia", witness_documents=True)
        assert (found.doc_id, found.rank) == expected
        assert found.source == "wikipedia" and found.document_digest
        assert store.search("photosynthesis", limit=1, not_source="wikipedia")[0].source == "books"

    def test_ranked_openings_keep_rank_provenance_and_witness_across_fallback(self, tmp_path):
        store = _seeded_store(tmp_path)
        query = "photosynthesis Armstrong"
        standard = store.search(query, witness_documents=True)
        readings = store.search(query, witness_documents=True, opening_chars=40)
        assert len(standard) == len(readings) == 3
        for original, reading in zip(standard, readings, strict=True):
            assert reading.doc_id == original.doc_id
            assert reading.rank == original.rank
            assert reading.source == original.source
            assert reading.document_digest == original.document_digest
            assert reading.snippet == store.body(reading.doc_id, max_chars=40)

    def test_and_semantics_with_or_fallback(self, tmp_path):
        store = _seeded_store(tmp_path)
        # No single document contains both topics: AND finds nothing,
        # the OR fallback still surfaces the individually relevant docs.
        hits = store.search("photosynthesis Armstrong", limit=3)
        titles = {h.title for h in hits}
        assert titles & {"Photosynthesis", "Apollo 11"}

    def test_reference_lookup_prioritizes_contiguous_matches_within_its_collection(self, tmp_path, monkeypatch):
        from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill

        store = LocalCorpusStore(tmp_path / "reference.db")
        store.add_documents([
            ("Field notes", "The survey took many hours. It describes channel incision in detail.", "geology"),
            ("Waterways", "Channel and incision are both indexed here. The channel is marked incision.", "geology"),
            ("Technical index", "Channel incision. Channel incision. Channel incision.", "engineering"),
        ])
        monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
        assert store.search("channel incision", limit=1, source="geology")[0].title == "Waterways"

        result = LocalReferenceSearchSkill._lookup(LocalReferenceInput(
            query="channel incision", collection="geology", limit=2,
        ))

        assert [hit["title"] for hit in result["results"]] == ["Field notes", "Waterways"]

    def test_phrase_reads_keep_all_terms_and_never_fall_back_to_unordered_hits(self, tmp_path):
        store = _seeded_store(tmp_path)
        assert store.holding("green pigment", up_to=1) == 1
        assert store.search("green pigment", as_written=True)[0].title == "Chlorophyll"
        assert store.holding("pigment green", up_to=1) == 0
        assert store.search("pigment green", as_written=True) == []
        prefix = "Chlorophyll is the green pigment in chloroplasts that absorbs light for photosynthesis most strongly in the"
        assert store.holding(prefix, up_to=1) == 1
        assert store.holding(prefix + " sea", up_to=1) == 0

    def test_fts_syntax_cannot_be_injected(self, tmp_path):
        store = _seeded_store(tmp_path)
        # FTS5 operators/quotes in user text must be neutralized, not raise.
        for hostile in (
            'moon" OR title:"',
            "NEAR(photosynthesis, 1)",
            "col:*  ( ) ^ \" '",
            "-",
        ):
            hits = store.search(hostile, limit=3)
            assert isinstance(hits, list)

    def test_absent_corpus_is_an_honest_miss(self, tmp_path):
        store = LocalCorpusStore(tmp_path / "never_created.db")
        assert store.search("anything", limit=3) == []
        assert store.document_count() == 0
        assert store.status()["exists"] is False

    def test_empty_query_returns_empty(self, tmp_path):
        store = _seeded_store(tmp_path)
        assert store.search("", limit=3) == []
        assert store.search("  !!  ", limit=3) == []

    def test_coverage_distinguishes_missing_and_interrupted_from_no_matches(self, tmp_path, monkeypatch):
        absent = LocalCorpusStore(tmp_path / "missing.db")
        with pytest.raises(LookupError):
            absent.search("photosynthesis", require_complete=True)

        store = _seeded_store(tmp_path)
        assert store.search("ceramics", require_complete=True) == []
        search = store._search_conn

        def interrupt(conn, *args, **kwargs):
            conn.set_progress_handler(lambda: 1, 1)
            return search(conn, *args, **kwargs)

        monkeypatch.setattr(store, "_search_conn", interrupt)
        with pytest.raises(TimeoutError):
            store.search("photosynthesis", require_complete=True)
        assert store.search("photosynthesis") == []

    def test_meta_roundtrip_and_status(self, tmp_path):
        store = _seeded_store(tmp_path)
        store.set_meta("wikipedia_pages_processed", "1234")
        assert store.get_meta("wikipedia_pages_processed") == "1234"
        status = store.status()
        assert status["documents"] == 3
        assert status["exists"] is True


class TestWikitextCleaning:
    def test_clean_strips_markup_preserves_prose(self):
        from tools.knowledge_substrate.ingest_wikipedia import clean_wikitext

        raw = (
            "{{Infobox planet|name=Mars}}\n"
            "'''Mars''' is the [[Solar System|fourth planet]] from the "
            "[[Sun]].<ref>NASA fact sheet</ref>\n"
            "== Exploration ==\n"
            "{| class=\"wikitable\"\n|rover|Curiosity\n|}\n"
            "Rovers include [https://nasa.gov Curiosity] and Perseverance."
            "<!-- hidden editorial note -->\n"
            "[[File:Mars.jpg|thumb|Mars photo]]"
        )
        cleaned = clean_wikitext(raw)
        assert "Mars is the fourth planet from the Sun." in cleaned
        assert "Exploration." in cleaned
        assert "Curiosity and Perseverance" in cleaned
        for artifact in ("{{", "[[", "<ref", "wikitable", "hidden editorial"):
            assert artifact not in cleaned

    def test_nested_templates_removed(self):
        from tools.knowledge_substrate.ingest_wikipedia import strip_templates

        assert strip_templates("a {{outer {{inner}} rest}} b").split() == ["a", "b"]


class TestBoundedIngest:
    def _write_fixture_dump(self, path: Path) -> None:
        import bz2

        pages = []
        for index in range(6):
            body = (
                f"'''Topic {index}''' is a test subject with enough prose to clear "
                "the minimum body threshold for indexing. " * 8
            )
            pages.append(
                "<page>"
                f"<title>Topic {index}</title><ns>0</ns><id>{index + 1}</id>"
                f"<revision><id>{index + 1}</id><text>{body}</text></revision>"
                "</page>"
            )
        # A redirect and a non-article page: both must be skipped.
        pages.append(
            "<page><title>Alias</title><ns>0</ns><id>90</id>"
            "<redirect title=\"Topic 0\"/>"
            "<revision><id>90</id><text>#REDIRECT [[Topic 0]]</text></revision></page>"
        )
        pages.append(
            "<page><title>Talk:Topic 0</title><ns>1</ns><id>91</id>"
            "<revision><id>91</id><text>discussion page prose</text></revision></page>"
        )
        xml = (
            '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">'
            + "".join(pages)
            + "</mediawiki>"
        )
        path.write_bytes(bz2.compress(xml.encode("utf-8")))

    def test_ingest_is_bounded_and_resumable(self, tmp_path):
        from tools.knowledge_substrate.ingest_wikipedia import ingest

        dump = tmp_path / "fixture.xml.bz2"
        self._write_fixture_dump(dump)
        db = tmp_path / "corpus.db"

        first = ingest(dump, db_path=db, max_pages=4)
        assert first["stop_reason"] == "max_pages"
        assert first["documents_indexed"] == 4

        second = ingest(dump, db_path=db, resume=True)
        assert second["stop_reason"] == "dump_exhausted"
        # Only the remaining articles were added; redirects/talk skipped.
        store = LocalCorpusStore(db)
        assert store.document_count() == 6
        hits = store.search("Topic 5 test subject", limit=2)
        assert hits and hits[0].title == "Topic 5"


    @staticmethod
    def _multistream(path: Path, articles: int) -> None:
        """A dump as Wikimedia writes it: the opening, pages a few to a stream, and the closing, each a bz2 stream of its own."""
        import bz2

        def page(n: int) -> str:
            if n % 7 == 3:
                return f'<page><title>Alias {n}</title><ns>0</ns><id>{n}</id><redirect title="Topic 0"/><revision><id>{n}</id><text>#REDIRECT</text></revision></page>'
            body = "Too short." if n % 7 == 5 else f"\'\'\'Topic {n}\'\'\' has enough prose, on [[Rivers|river]] number {n}, to be kept. " * 8
            return f"<page><title>Topic {n}</title><ns>0</ns><id>{n}</id><revision><id>{n}</id><text>{body}</text></revision></page>"

        streams = ['<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/"><siteinfo><sitename>W</sitename></siteinfo>']
        streams += ["".join(page(n) for n in range(at, min(at + 3, articles))) for at in range(0, articles, 3)]
        path.write_bytes(b"".join(bz2.compress(one.encode()) for one in (*streams, "</mediawiki>")))

    def test_several_processes_take_in_exactly_what_one_does_and_in_the_same_order(self, tmp_path):
        import sqlite3

        from tools.knowledge_substrate.ingest_wikipedia import _streams, ingest

        dump = tmp_path / "enwiki-multistream.xml.bz2"
        self._multistream(dump, 80)
        assert len(_streams(dump)) == 30
        kept = {}
        for workers in (1, 3):
            db = tmp_path / f"{workers}.db"
            first = ingest(dump, db_path=db, workers=workers, max_pages=20)
            second = ingest(dump, db_path=db, workers=workers, resume=True)
            assert first["stop_reason"] == "max_pages" and second["stop_reason"] == "dump_exhausted"
            with sqlite3.connect(db) as conn:
                kept[workers] = conn.execute("SELECT d.id, d.title, f.body FROM docs d JOIN docs_fts f ON f.rowid = d.id ORDER BY d.id").fetchall()
            assert second["pages_processed"] == 80 - len(range(3, 80, 7))
        assert kept[1] == kept[3] and len(kept[1]) == 80 - len(range(3, 80, 7)) - len(range(5, 80, 7))


class TestReferenceRetrievalLane:
    def test_reference_store_registers_and_serves(self, tmp_path, monkeypatch):
        import core.knowledge.local_corpus as corpus_mod
        from core.memory.intentional_retrieval import (
            IntentionalRetriever,
            MemoryStoreType,
        )

        store = _seeded_store(tmp_path)
        monkeypatch.setattr(corpus_mod, "_store", store)

        retriever = IntentionalRetriever()
        wired = retriever.wire_default_stores()
        assert MemoryStoreType.REFERENCE.value in wired

        adapter = retriever._adapters[MemoryStoreType.REFERENCE]
        results = list(adapter("who first landed humans on the moon", 3))
        assert results
        assert any("Apollo 11" in str(r.get("content", "")) for r in results)
        assert all(
            r.get("metadata", {}).get("provenance") == "local_corpus" for r in results
        )

    def test_empty_corpus_does_not_register_reference_lane(self, tmp_path, monkeypatch):
        import core.knowledge.local_corpus as corpus_mod
        from core.memory.intentional_retrieval import (
            IntentionalRetriever,
            MemoryStoreType,
        )

        monkeypatch.setattr(
            corpus_mod, "_store", LocalCorpusStore(tmp_path / "empty.db")
        )
        retriever = IntentionalRetriever()
        wired = retriever.wire_default_stores()
        assert MemoryStoreType.REFERENCE.value not in wired


class TestContinuousGrowth:
    def test_retained_document_insert_is_deduped_by_artifact(self, tmp_path):
        """The corpus accretes from verified lived research — once per
        artifact, provenance-tagged, searchable immediately."""
        store = _seeded_store(tmp_path)
        first = store.add_retained_document(
            "quantum error correction thresholds",
            "Verified research note: surface codes tolerate ~1% physical "
            "error rates; below threshold, logical error falls exponentially "
            "with code distance.",
            artifact_id="artifact-123",
        )
        again = store.add_retained_document(
            "quantum error correction thresholds",
            "duplicate content",
            artifact_id="artifact-123",
        )
        assert first is True
        assert again is False, "same artifact must not be re-inserted"
        hits = store.search("surface codes physical error threshold", limit=2)
        assert hits and hits[0].source == "web_retained"

    def test_publication_receipt_keeps_freshness_and_material_bound_to_the_document(self, tmp_path, monkeypatch):
        from dataclasses import replace

        from core.epistemics.checked_answer import published_library_reading
        from core.epistemics.what_she_has_verified import source_text_digest
        from core.knowledge import local_corpus

        store = _seeded_store(tmp_path)
        monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: store)
        observed = time.time() - 172800
        body = "These ink samples contain carbon particles."
        digest = source_text_digest(body)
        first = local_corpus.PublishedPassage(body, "https://example.edu/ink", digest, observed)
        note_digest = source_text_digest(body)
        assert store.add_retained_document("Technical ink", body, artifact_id="attested", publication=first)
        hit, = store.search("carbon particles", limit=1)
        doc = hit.doc_id

        assert not store.add_retained_document(
            "Technical ink", body, artifact_id="attested",
            publication=replace(first, fetched_at=observed + 86400, url="https://another.edu/ink"),
        )
        assert store.published_passage(doc) == (first, body)
        refreshed = replace(first, fetched_at=observed + 3600)
        assert not store.add_retained_document("Technical ink", body, artifact_id="attested", publication=refreshed)
        assert not store.add_retained_document("Technical ink", body, artifact_id="attested", publication=first)
        assert store.published_passage(doc) == (refreshed, body)
        assert published_library_reading(doc, note_digest=note_digest).material_digest == digest
        assert published_library_reading(doc, note_digest=source_text_digest("A different document.")) is None

    def test_rebuild_swap_replaces_corpus_atomically(self, tmp_path):
        """Refresh mode: a new dump ingests beside the live corpus and
        swaps in atomically only on completion."""
        import bz2
        import os

        live = tmp_path / "corpus.db"
        LocalCorpusStore(live).add_documents(
            [("Old article", "stale content from the previous snapshot " * 10,
              "wikipedia")]
        )

        body = "Fresh snapshot content about lunar geology and basalt plains. " * 8
        xml = (
            '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">'
            "<page><title>Lunar geology</title><ns>0</ns><id>1</id>"
            f"<revision><id>1</id><text>{body}</text></revision></page>"
            "</mediawiki>"
        )
        dump = tmp_path / "new.xml.bz2"
        dump.write_bytes(bz2.compress(xml.encode("utf-8")))

        from tools.knowledge_substrate.ingest_wikipedia import ingest

        rebuild = tmp_path / "corpus.db.rebuild.tmp"
        summary = ingest(dump, db_path=rebuild)
        assert summary["stop_reason"] == "dump_exhausted"
        os.replace(rebuild, live)

        refreshed = LocalCorpusStore(live)
        assert refreshed.document_count() == 1
        hits = refreshed.search("lunar geology basalt", limit=1)
        assert hits and hits[0].title == "Lunar geology"
        assert refreshed.search("stale content previous", limit=1)[0:0] == []


class TestANewerDumpKeepsWhatSheKept:
    """A newer Wikipedia replaces the old one. The pages her own searches kept are hers and come with her."""

    @staticmethod
    def _dump(path: Path, title: str, body: str) -> Path:
        import bz2

        path.write_bytes(bz2.compress((
            '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">'
            f"<page><title>{title}</title><ns>0</ns><id>1</id><revision><id>1</id><text>{body}</text></revision></page></mediawiki>"
        ).encode()))
        return path

    @staticmethod
    def _run(monkeypatch, *said: str) -> int:
        import sys

        from tools.knowledge_substrate import ingest_wikipedia

        monkeypatch.setattr(sys, "argv", ["ingest_wikipedia.py", *said])
        return ingest_wikipedia.main()

    @pytest.fixture
    def hers(self, tmp_path):
        from core.knowledge.local_corpus import PublishedPassage
        from core.knowledge.passage_index import build

        live = LocalCorpusStore(tmp_path / "corpus.db")
        live.add_documents([(f"Old article {n}", "Stale words about the moon. " * 12, "wikipedia") for n in range(5)])
        observed = PublishedPassage("Oak galls were boiled for ink.", "https://example.org/ink", "a" * 64, time.time() - 60)
        assert live.add_retained_document("Ink", "Oak galls were boiled for ink.", artifact_id="ink", publication=observed)
        assert live.add_retained_document("A heron", "The heron stood in the river all morning.", artifact_id="heron")
        build(tmp_path / "corpus.db", tmp_path / "paragraphs.tantivy")
        return live, observed

    def test_her_pages_come_with_their_records_and_can_be_found(self, tmp_path, monkeypatch, hers):
        from core.knowledge.passage_index import PassageIndex

        _live, observed = hers
        dump = self._dump(tmp_path / "enwiki-20261201-pages.xml.bz2", "Lunar geology", "Fresh words about basalt plains. " * 12)
        assert self._run(monkeypatch, "--dump", str(dump), "--db", str(tmp_path / "corpus.db"), "--rebuild") == 0
        new = LocalCorpusStore(tmp_path / "corpus.db")
        assert new.document_count() == 3 and new.snapshot_date() == "2026-12-01"
        (ink,) = new.search("oak galls boiled ink", limit=1)
        assert new.published_passage(ink.doc_id) == (observed, "Oak galls were boiled for ink.")
        # Kept before, so neither is kept a second time.
        assert not new.add_retained_document("Ink", "Oak galls were boiled for ink.", artifact_id="ink", publication=observed)
        assert not new.add_retained_document("A heron", "The heron stood in the river all morning.", artifact_id="heron")
        index = PassageIndex(tmp_path / "paragraphs.tantivy", tmp_path / "corpus.db")
        assert [one.title for one in index.search("a heron in the river", limit=1)] == ["A heron"]
        assert [one.title for one in index.search("basalt plains", limit=1)] == ["Lunar geology"]
        assert LocalCorpusStore(tmp_path / "corpus.db.before").document_count() == 7

    def test_a_copy_kept_beside_changes_nothing_and_her_pages_are_carried_once(self, tmp_path, monkeypatch, hers):
        from tools.knowledge_substrate.ingest_wikipedia import carry_what_she_kept

        dump = self._dump(tmp_path / "new.xml.bz2", "Lunar geology", "Fresh words about basalt plains. " * 12)
        assert self._run(monkeypatch, "--dump", str(dump), "--db", str(tmp_path / "corpus.db"), "--rebuild", "--stay-beside") == 0
        assert LocalCorpusStore(tmp_path / "corpus.db").document_count() == 7
        beside = tmp_path / "corpus.db.rebuild.tmp"
        assert LocalCorpusStore(beside).document_count() == 3
        assert carry_what_she_kept(tmp_path / "corpus.db", beside) == 0 and LocalCorpusStore(beside).document_count() == 3

    def test_what_she_keeps_while_the_new_copy_waits_is_not_lost(self, tmp_path, monkeypatch, hers):
        from core.knowledge.passage_index import PassageIndex

        live, _observed = hers
        dump = self._dump(tmp_path / "new.xml.bz2", "Lunar geology", "Fresh words about basalt plains. " * 12)
        assert self._run(monkeypatch, "--dump", str(dump), "--db", str(tmp_path / "corpus.db"), "--rebuild", "--stay-beside") == 0
        assert live.add_retained_document("A ferry", "The ferry crosses at noon in winter.", artifact_id="ferry")
        assert self._run(monkeypatch, "--db", str(tmp_path / "corpus.db"), "--finish") == 0
        new = LocalCorpusStore(tmp_path / "corpus.db")
        assert new.document_count() == 4
        assert not new.add_retained_document("A ferry", "The ferry crosses at noon in winter.", artifact_id="ferry")
        index = PassageIndex(tmp_path / "paragraphs.tantivy", tmp_path / "corpus.db")
        assert [one.title for one in index.search("when does the ferry cross", limit=1)] == ["A ferry"]
        assert [one.title for one in index.search("a heron in the river", limit=1)] == ["A heron"]

    def test_there_is_nothing_to_finish_where_nothing_was_built(self, tmp_path, monkeypatch, hers):
        with pytest.raises(RuntimeError, match="not built"):
            self._run(monkeypatch, "--db", str(tmp_path / "corpus.db"), "--finish")
        assert LocalCorpusStore(tmp_path / "corpus.db").document_count() == 7

    def test_a_library_being_written_to_is_not_changed_over(self, tmp_path, hers):
        import sqlite3

        from tools.knowledge_substrate.ingest_wikipedia import change_over

        LocalCorpusStore(tmp_path / "new.db").add_documents([("Lunar geology", "Fresh words. " * 30, "wikipedia")])
        (tmp_path / "new.tantivy").mkdir()
        reading = sqlite3.connect(tmp_path / "corpus.db")
        writing = sqlite3.connect(tmp_path / "corpus.db")
        reading.execute("BEGIN")
        reading.execute("SELECT count(*) FROM docs").fetchone()
        writing.execute("INSERT INTO meta(key, value) VALUES('now', 'writing')")
        writing.commit()
        try:
            with pytest.raises(RuntimeError, match="written to"):
                change_over(tmp_path / "new.db", tmp_path / "new.tantivy", tmp_path / "corpus.db", tmp_path / "paragraphs.tantivy")
        finally:
            reading.close()
            writing.close()
        assert LocalCorpusStore(tmp_path / "corpus.db").document_count() == 7
