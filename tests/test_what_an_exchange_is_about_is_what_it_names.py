"""What an exchange is about is the things it names that her library knows, each read by what the exchange means.

LIVE 27 November 2026 her wants were words: "parameter", "hash", "quiet hours", "this reply", "flights", "too cool".
Bryan: "I dont want to be keywords. We need real systems engineering there."
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest

from core.conation import what_an_exchange_is_about as about
from core.conation.what_an_exchange_is_about import CHANCE_DRAWN, READ_AS, WhatItIsAbout
from core.knowledge.local_corpus import CorpusHit

pytestmark = pytest.mark.unit

#: What the stand-in encoder reads a text as: how often it says each of these.
SENSE = ("tide", "pool", "anemone", "shell", "sea", "lisbon", "portugal", "capital", "city", "flight", "film", "actor",
         "director", "cat", "browser", "web", "page", "game", "moth", "village", "river", "song", "album", "reply")
FILLER = ("moth", "village", "river", "song", "album")


def _vectors(texts):
    out = []
    for text in texts:
        lowered = str(text).lower()
        out.append([float(lowered.count(word)) + 0.01 for word in SENSE])
    return out


class Library:
    """Her library standing in: documents by title, each body a few of the stand-in encoder's words."""

    def __init__(self, documents, *, indexed=True):
        filler = [(f"Place {i}", f"A {FILLER[i % 5]} near a {FILLER[(i + 2) % 5]}" + (" by the sea" if i % 7 == 0 else ""))
                  for i in range(2 * CHANCE_DRAWN)]
        self.docs = {i + 1: (title, body) for i, (title, body) in enumerate([*filler, *documents])}
        self.indexed = indexed

    def has_title_index(self):
        return self.indexed

    def _hit(self, doc_id):
        return CorpusHit(self.docs[doc_id][0], "", "wikipedia", 0.0, doc_id)

    def titled(self, name, *, limit=32):
        name = name.casefold()
        return [self._hit(i) for i, (title, _body) in self.docs.items()
                if title.casefold() == name or title.casefold().startswith((name + " (", name + ", "))][:limit]

    def titled_many(self, names, *, limit=32, passage_chars=None):
        return {
            name: [replace(hit, snippet=self.body(hit.doc_id, max_chars=passage_chars))
                   for hit in self.titled(name, limit=limit)]
            for name in names
        }

    def body(self, doc_id, *, max_chars=20000):
        return self.docs[doc_id][1][:max_chars]

    def largest_id(self):
        return max(self.docs)

    def documents(self, doc_ids, *, passage_chars=None):
        return [replace(self._hit(i), snippet=self.body(i, max_chars=passage_chars))
                for i in doc_ids if i in self.docs]

    def search(self, words, limit=5, *, opening_chars=None, **_how):
        used = [(body.lower().count(words.lower()), i) for i, (_title, body) in self.docs.items() if words.lower() in body.lower()]
        return [replace(self._hit(i), snippet=self.body(i, max_chars=opening_chars))
                for _count, i in sorted(used, reverse=True)[:limit]]


@pytest.fixture(scope="module")
def grammar():
    spacy = pytest.importorskip("spacy")
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("no English grammar model on this machine")


def _reader(grammar, documents, **how):
    return WhatItIsAbout(store=Library(documents, **how), vectors=_vectors, grammar=grammar)


TIDE = [("Tide pool", "A tide pool is a pool by the sea left by the tide, where an anemone and a shell are found."),
        ("Anemone", "An anemone is an animal of the sea that holds to a shell in a tide pool."),
        ("Reply", "A reply is what is said back to a message or a page."), ("Thanks", "Thanks is a song from an album.")]


def test_what_an_exchange_dwells_on_is_what_it_is_about_and_what_points_at_the_reply_is_not(grammar):
    reader = _reader(grammar, TIDE)
    read = reader.read("Do the tide pools by the sea keep an anemone all year?", "An anemone holds a shell in a tide pool, yes.")
    assert {subject.title for subject in read} >= {"Tide pool", "Anemone"}
    anemone = next(subject for subject in read if subject.title == "Anemone")
    assert anemone.named_in == frozenset({0, 1}) and anemone.chance < about.WRONG
    # "this reply" is the reply at hand, by its determiner; "Thanks" names a song the exchange is not about.
    assert reader.read("That's too cool! Thanks for this reply.", "You're welcome, I'm glad it helped.") == []


LISBON = [("Lisbon", "Lisbon is the capital city of Portugal, with a flight to every city."),
          ("Lisbon (1999 film)", "Lisbon is a film by a director, with an actor on a flight to the city."),
          ("Lisbon (disambiguation)", "Lisbon may refer to: the city, a film.")]


def test_the_primary_sense_of_a_name_stands_unless_the_exchange_sets_another_apart(grammar):
    reader = _reader(grammar, LISBON)
    flights = reader.read("Can you find a cheap flight to Lisbon, the city?", "There is a flight to the capital of Portugal.")
    assert [subject.title for subject in flights] == ["Lisbon"], "the film says flight and city too, and the city is meant"
    film = reader.read("Who was the director of the film Lisbon, and which actor was in the film?", "The director cast an actor.")
    assert [subject.title for subject in film] == ["Lisbon (1999 film)"]
    assert all("disambiguation" not in subject.title for subject in [*flights, *film])


def test_a_name_is_meant_only_where_the_exchange_comes_nearer_its_document_than_its_company(grammar):
    browser = [("Browser (cat)", "Browser is a cat that lived in a library."),
               *[(f"Web {i}", "A web browser shows a web page; a browser game runs in the browser.") for i in range(4)]]
    reader = _reader(grammar, browser)
    read = reader.read("I'd love a game that runs in the browser, on a web page.", "I'll make the game for a web browser.")
    assert "Browser (cat)" not in {subject.title for subject in read}



def test_comparison_cohorts_share_one_read_and_keep_each_candidate_score(grammar, monkeypatch):
    reader = _reader(grammar, TIDE)
    said = ("The tide pool has a sea anemone.", "An anemone keeps its shell in the tide pool.")
    received = []

    def compared(texts):
        received.append(tuple(texts))
        return _vectors(texts)

    monkeypatch.setattr(reader, "_vectors", compared)
    monkeypatch.setattr(reader, "_company_of", lambda phrase, _doc_id: ["A village", f"A river with {phrase}"])
    first = reader.read(*said)
    assert {subject.title for subject in first} >= {"Tide pool", "Anemone"}
    comparisons = [texts for texts in received if "A village" in texts]
    assert len(comparisons) == 1 and len(comparisons[0]) >= 3
    assert comparisons[0].count("A village") == 1

    received.clear()
    monkeypatch.setattr(reader, "_vectors", lambda texts: [] if tuple(texts) in comparisons else compared(texts))
    assert reader.read(*said) == first
    assert len([texts for texts in received if "A village" in texts]) > 1


def test_comparison_documents_use_the_complete_name_and_skip_its_defining_page(tmp_path):
    from core.knowledge.local_corpus import LocalCorpusStore

    corpus = LocalCorpusStore(tmp_path / "comparison.sqlite3")
    corpus.add_documents([
        ("Blue glass", "Blue glass is a material.", "fixture"),
        ("Design notebook", "An example uses blue glass in the border.", "fixture"),
        ("Lighting", "The blue lamp reflects from the glass window.", "fixture"),
        ("Window", "Glass in a window reflects a lamp.", "fixture"),
    ])
    defining = corpus.by_title("Blue glass")
    assert defining is not None
    reader = WhatItIsAbout(store=corpus, vectors=_vectors)
    assert reader._company_of("blue glass", defining.doc_id) == [
        "Design notebook: An example uses blue glass in the border.",
    ]


@pytest.mark.parametrize("unavailable", ["search", "encoder"])
def test_an_unmeasured_comparison_does_not_become_a_subject_or_a_completed_read(grammar, monkeypatch, unavailable):
    reader = _reader(grammar, TIDE)
    said = ("The tide pool has an anemone.", "An anemone holds its shell in the tide pool.")
    company = ["A village elsewhere", "A different river"]
    checked = False

    def comparison(phrase, _doc_id):
        if "anemone" not in phrase.casefold():
            return []
        if unavailable == "search" and not checked:
            raise TimeoutError("comparison documents not read")
        return company

    def measured(texts):
        if unavailable == "encoder" and not checked and texts == company:
            return []
        return _vectors(texts)

    monkeypatch.setattr(reader, "_company_of", comparison)
    monkeypatch.setattr(reader, "_vectors", measured)
    assert {subject.title for subject in reader.read(*said)} == {"Tide pool"}
    assert reader.read_already(*said) is None
    checked = True
    assert {subject.title for subject in reader.read(*said)} == {"Tide pool", "Anemone"}
    assert reader.read_already(*said) is not None


def test_without_her_librarys_title_index_or_her_encoder_nothing_is_a_subject(grammar, monkeypatch):
    recorded = []
    monkeypatch.setattr(about, "record_degradation", lambda *args, **kwargs: recorded.append(kwargs.get("action")))
    unindexed = _reader(grammar, TIDE, indexed=False)
    assert unindexed.read("The tide pool has an anemone.") == [] and unindexed.read("An anemone again.") == []
    assert len(recorded) == 1, "said once, not on every exchange"
    blind = WhatItIsAbout(store=Library(TIDE), vectors=lambda texts: [], grammar=grammar)
    assert blind.read("The tide pool has an anemone.") == [] and "encoder" in blind.why_not()


def test_what_was_read_is_kept_and_what_was_not_is_read_beside_her(grammar):
    reader = _reader(grammar, TIDE)
    said = ("The tide pool by the sea has an anemone.", "The anemone holds a shell.")
    assert reader.read_already(*said) is None
    first = reader.read(*said)
    assert reader.read_already(*said) == first
    other = ("An anemone in a tide pool by the sea.",)
    assert reader.read_soon(*other) is None, "nothing yet: it is being read beside her"
    for _ in range(200):
        if reader.read_already(*other) is not None:
            break
        time.sleep(0.01)
    assert {subject.title for subject in reader.read_already(*other)} >= {"Anemone"}


def test_cached_subjects_stay_readable_while_the_grammar_loads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from core.language import english_grammar

    reader = WhatItIsAbout(store=Library(TIDE), vectors=_vectors)
    phrase = ("A tide pool.",)
    reader._read_before[phrase] = (None, [])
    entered, release = Event(), Event()
    grammar = SimpleNamespace(meta={"lang": "en", "name": "core_web_lg"})

    def load():
        entered.set()
        assert release.wait(3)
        return grammar

    monkeypatch.setattr(english_grammar, "whole", load)
    with ThreadPoolExecutor(max_workers=2) as workers:
        loading = workers.submit(reader.grammar)
        try:
            assert entered.wait(1)
            assert workers.submit(reader.read_already, *phrase).result(timeout=1) == []
        finally:
            release.set()
        assert loading.result(timeout=1) is grammar


def test_a_refused_subject_worker_does_not_disable_later_reading(monkeypatch):
    reader = WhatItIsAbout(store=Library(TIDE), vectors=_vectors)
    read = []
    monkeypatch.setattr(reader, "read", lambda *words: read.append(words))
    degraded = []
    monkeypatch.setattr(about, "record_degradation", lambda *args, **kwargs: degraded.append(args))
    started = []

    class Thread:
        def __init__(self, *, target, **_):
            self.target = target

        def start(self):
            started.append(True)
            if len(started) == 1:
                raise RuntimeError("worker admission unavailable")
            self.target()

    monkeypatch.setattr(about, "threading", type("Threads", (), {"Thread": Thread}))
    assert reader.read_soon("The tide pool.") is None
    assert read == [] and len(degraded) == 1
    assert reader.read_soon("The anemone.") is None
    assert read == [("The anemone.",)]


def test_exchange_comparisons_and_cached_results_follow_the_same_encoder_revision(grammar, monkeypatch):
    reader = _reader(grammar, TIDE)
    said = ("The tide pool has an anemone.", "An anemone holds its shell in the tide pool.")
    space = 1
    monkeypatch.setattr(reader, "meaning_space", lambda: space)
    assert reader.read(*said)
    assert reader.read_already(*said)

    space = 2
    assert reader.read_already(*said) is None
    monkeypatch.setattr(reader, "_company_of", lambda phrase, _: ["A village", f"A river beside {phrase}"])
    switched = False

    def measured(texts):
        nonlocal space, switched
        if "A village" in texts and not switched:
            space = 3
            switched = True
        return _vectors(texts)

    monkeypatch.setattr(reader, "_vectors", measured)
    assert reader.read(*said) == []
    assert switched and reader.read_already(*said) is None
    assert reader.read(*said)
    assert reader.read_already(*said)


def test_the_name_of_a_thing_read_from_her_library_is_its_title_without_its_sense():
    assert about.name_of("Parameter (computer programming)") == "Parameter"
    assert about.name_of("Monterey, California") == "Monterey"
    assert about.name_of("Tide pool") == "Tide pool"


def test_her_record_lets_go_of_the_subjects_it_kept_as_words_once(tmp_path):
    from core.conation.what_she_wants import SCHEMA, Thing, WhatSheWants

    path = tmp_path / "wants.json"
    words = Thing(key="topic:this reply", label="this reply")
    person = Thing(key="person:bryan", label="bryan")
    path.write_text(json.dumps({"schema": SCHEMA, "things": [words.to_dict(), person.to_dict()]}), encoding="utf-8")
    record = WhatSheWants(path)
    assert record.thing("topic:this reply") is None and record.thing("person:bryan") is not None
    assert [row["key"] for row in record._words_let_go] == ["topic:this reply"]
    from core.conation.what_she_wants import _save

    _save(record)
    from core.runtime.atomic_writer import flush_writes_behind

    flush_writes_behind()
    kept = json.loads(path.read_text(encoding="utf-8"))
    assert kept["subjects_read_as"] == READ_AS and [row["key"] for row in kept["words_let_go"]] == ["topic:this reply"]
    record.met(["topic:Tide pool"], 0.5, reachable=["topic:Tide pool"], labels={"topic:Tide pool": "Tide pool"})
    _save(record)
    flush_writes_behind()
    again = WhatSheWants(path)
    assert again.thing("topic:Tide pool") is not None, "a subject read as a thing is kept as one"


def test_tied_null_comparisons_do_not_support_a_subject():
    assert about._t_beyond(0.15, [0.15] * 21) == (float("-inf"), 1.0)
    assert about._t_beyond(0.125, [0.25] * 21) == (float("-inf"), 1.0)
    assert about._t_beyond(0.5, [0.25] * 21) == (float("inf"), 0.0)
