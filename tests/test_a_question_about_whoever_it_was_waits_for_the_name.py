"""A request for who did a thing, and then for something about them: the second question is put with the name the first found."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, Field

from core.agency import steps_worked_out as joined
from core.agency.task_result_bindings import WHO_IT_WAS, ResultBinding, named_port, output_digest
from core.language import questions_in_full as questions
from core.runtime.argument_types import InquiryContent
from core.search import who_it_was as who

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("grammars_loaded")]


@pytest.mark.parametrize("said, words, whose", [
    ("Look up who painted Guernica and tell me when he died.", ["he"], [False]),
    ("Find out who wrote Middlemarch and where her house was.", ["her"], [True]),
    ("Look up who was the architect of the bridge and tell me when he died.", [], []),  # he is the architect, so it is put in full
    ("Look up Alan Turing and tell me where he studied.", [], []),
    ("Find out what struck the tower and when it fell.", [], []),
    ("Look up who wrote Gone with the Wind. Then tell me how she died.", ["she"], [False]),  # a title with an act in it
    ("Find out who wrote To Kill a Mockingbird and when she died.", ["she"], [False]),
])
def test_a_word_for_whoever_was_asked_after_is_told_from_one_for_somebody_named(said, words, whose):
    found = questions.whoever_it_was(said)
    assert ([said[start:stop] for start, stop, _whose in found], [one for *_at, one in found]) == (words, whose)


def test_what_is_only_asked_is_never_put_in_for_a_word():
    said = "Search for who invented the theremin, then look up where he lived."
    assert questions.in_full(said) == said


def test_two_questions_joined_under_one_act_are_two_parts():
    cut = lambda said: [words for words, _at, _after in joined._the_parts(said)[1]]
    assert cut("Find out who painted Guernica and when he died.") == ["Find out who painted Guernica", "when he died"]
    assert len(cut("Find out who painted Guernica and Las Meninas.")) == 1


@pytest.mark.parametrize("asked, form", [
    ("who painted Guernica", "{} painted Guernica."),
    ("Who was it designed by?", "it was designed by {}."),
    ("when he died", None), ("the painter of Guernica", None),
])
def test_a_question_that_asks_who_is_said_as_a_statement(asked, form):
    assert who.put_as_said(asked) == form


@pytest.fixture
def bears_out(monkeypatch):
    """Supply name spans so the claim check runs independently of name recognition."""
    monkeypatch.setattr(who, "_people_in", lambda sentence: [
        name for name in ("Pablo Picasso", "Paloma Picasso", "Picasso", "Dora Maar", "John Fowler", "Benjamin Baker")
        if name in sentence and (name != "Picasso" or "Pablo Picasso" not in sentence and "Paloma Picasso" not in sentence)])
    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_likely_each_follows",
                        lambda *_: pytest.fail("A model score cannot supply a dependent search argument."))


@pytest.mark.parametrize("said, name", [
    ([("a", "Pablo Picasso painted Guernica in 1937."), ("b", "Pablo Picasso painted Guernica in Paris.")], "Pablo Picasso"),
    ([("a", "Guernica was painted by Pablo Picasso in 1937."), ("b", "Picasso, who painted Guernica, was born Pablo Picasso.")], "Pablo Picasso"),
    ([("a", "Guernica is a painting by Pablo Picasso."), ("b", "Pablo Picasso painted Guernica in Paris.")], "Pablo Picasso"),
    ([("a", "Guernica painted Pablo Picasso."), ("b", "Pablo Picasso painted Guernica in Paris.")], None),  # the parts the other way round
    # One sentence printed on two pages is one telling.
    ([("a", "Pablo Picasso painted Guernica in Paris."), ("b", "Pablo Picasso painted Guernica in Paris.")], None),
    # One page's fuller name may be somebody else's.
    ([("a", "Paloma Picasso painted Guernica in Paris."), ("b", "Picasso painted Guernica for the pavilion.")], None),
    ([("a", "Pablo Picasso painted Guernica in 1937."), ("a", "Picasso painted Guernica in Paris.")], None),  # one page, twice
    ([("a", "Dora Maar photographed Guernica."), ("b", "Dora Maar was there for Guernica.")], None),
])
def test_a_name_is_given_where_two_pages_bear_it_out(bears_out, said, name):
    assert who.who_it_was("who painted Guernica", said) == name


def test_two_names_as_well_borne_out_come_to_neither(bears_out):
    said = [(page, f"{name} designed the bridge with others.") for page in "ab" for name in ("John Fowler", "Benjamin Baker")]
    assert who.who_it_was("who designed the bridge", said) is None


@pytest.mark.parametrize("second", [
    "They say Pablo Picasso painted Guernica in 1937.",
    "Pablo Picasso painted Guernica in 1937?",
    "Pablo Picasso painted Guernica in 1937, supposedly.",
    'The sentence "Pablo Picasso painted Guernica" is printed here.',
    "Pablo Picasso painted Guernica in 1937, but the record could be wrong.",
    "In Madrid today, Pablo Picasso painted Guernica…",
])
def test_a_dependent_lookup_requires_two_observed_assertions(bears_out, second):
    assert who.who_it_was("who painted Guernica", [
        ("a", "Pablo Picasso painted Guernica in Paris."), ("b", second)]) is None


class Asked(BaseModel):
    query: Annotated[str, InquiryContent(topic_particles=frozenset({("look", "up")}))] = Field(description="What to look up")


def planned(monkeypatch, said):
    from core.cognition import working_out_how

    library = SimpleNamespace(name="library", description="Look things up in books.", enabled=True, input_model=Asked)
    monkeypatch.setattr(working_out_how, "worked_out", lambda said, *_a, **_k: [
        working_out_how.Planned("library", said, (), 1.0)] if "who" in said else [])
    monkeypatch.setattr(joined, "_filled", lambda tool, registration, words, before, catalog, local: joined.Given(
        tool, words, {"query": joined._asked_of_it(Asked.model_fields["query"], words)[0]}))
    return joined.steps_worked_out(said, {"library": library})


def test_the_second_question_waits_for_the_name_the_first_finds(monkeypatch):
    found = planned(monkeypatch, "Look up who painted Guernica and tell me when he died.")
    first, second = found.steps
    assert (first.arguments, second.arguments) == ({"query": "who painted Guernica"}, {})
    assert (second.takes, second.put_in, second.after) == ({"query": (0, f"{WHO_IT_WAS}who painted Guernica")}, {"query": "when {} died"}, (0,))


def test_the_words_a_result_is_put_in_are_part_of_what_was_admitted():
    plain, put = ResultBinding("s0", WHO_IT_WAS), ResultBinding("s0", WHO_IT_WAS, "when {} died")
    assert (plain.said_with("Ada Lovelace"), put.said_with("Ada Lovelace")) == ("Ada Lovelace", "when Ada Lovelace died")
    with pytest.raises(ValueError):
        ResultBinding("s0", WHO_IT_WAS, "when he died")
    digests = {output_digest("p", "s1", "library", 1, arguments={}, inputs={"query": one}, parents={}, outputs={}, ports={})
               for one in (plain, put)}
    assert len(digests) == 2


def test_a_search_gives_the_name_its_pages_agree_on(bears_out):
    def found(*pages: str) -> dict[str, Any]:
        # As her library gives them: one source for all, and an id for each.
        return {"ok": True, "results": [{"source": "wikipedia", "doc_id": at, "snippet": text} for at, text in enumerate(pages)]}

    port = named_port(f"{WHO_IT_WAS}who painted Guernica")
    both = found("Pablo Picasso painted Guernica in 1937. It hangs in Madrid.", "In Paris Pablo Picasso painted Guernica in a month.")
    assert port.capture(both, max_bytes=1000) == "Pablo Picasso"
    for nobody in (found("Pablo Picasso painted Guernica in 1937."), {**both, "ok": False}):
        with pytest.raises(ValueError):
            port.capture(nobody, max_bytes=1000)


def test_search_aliases_and_unattributed_results_cannot_supply_a_second_source(bears_out):
    canonical = "https://catalog.example/painting"
    pages = [
        {"fetched": True, "resolved_url": canonical + "?first", "canonical_url": canonical,
         "text": "Pablo Picasso painted Guernica in 1937."},
        {"fetched": True, "resolved_url": canonical + "?second", "canonical_url": canonical,
         "text": "Pablo Picasso painted Guernica in Paris."},
        {"title": "Anonymous excerpt", "text": "Pablo Picasso painted Guernica for the pavilion."},
    ]
    with pytest.raises(ValueError):
        named_port(f"{WHO_IT_WAS}who painted Guernica").capture({"ok": True, "chunks": pages}, max_bytes=1000)


@pytest.mark.parametrize(("said", "asks"), [
    # What the preposition at the end goes with stands first, and is part of the question.
    ("tell me which country he came from", "which country he came from"),
    ("tell me which school she went to", "which school she went to"),
    ("tell me which university he taught at", "which university he taught at"),
])
def test_a_question_that_ends_in_a_preposition_is_read_from_its_first_word(said, asks):
    from core.language.questions_in_full import the_question_in

    found = the_question_in(said)
    assert found is not None and said[slice(*found[:2])] == asks


def test_a_title_her_grammar_takes_for_the_act_is_kept_whole():
    assert who.put_as_said("who wrote Gone with the Wind") == "{} wrote Gone with the Wind."


def test_her_library_quotes_what_answers_and_not_the_whole_record(monkeypatch):
    from types import SimpleNamespace

    from core.knowledge import local_corpus
    from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill

    def hit(at, snippet):
        return SimpleNamespace(source="wikipedia", doc_id=at, snippet=snippet, source_result=lambda: {"doc_id": at, "snippet": snippet})

    hits = [hit(1, "The Forth Bridge was opened in 1890 by the Prince of Wales. Painters were at work on it for decades after that."),
            hit(2, "Trains first crossed when the Forth Bridge opened, in 1890.")]
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: SimpleNamespace(
        db_path=SimpleNamespace(exists=lambda: True), search=lambda *_a, **_k: hits))
    result = LocalReferenceSearchSkill._lookup(LocalReferenceInput(query="when the Forth Bridge opened"))
    assert "1890" in result["summary"] and "doc_id" not in result["summary"]
    assert len(result["results"]) == 2


def test_a_search_of_the_engines_own_gives_a_name_and_takes_one_and_nothing_else_does():
    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.agency.task_result_bindings import NamedText, port_among

    registry, name = AutonomousTaskEngine(None)._tool_registry, f"{WHO_IT_WAS}who painted Guernica"
    gives = {tool for tool, adapter in registry.items() if port_among(getattr(adapter, "result_ports", {}), name) is not None}
    assert {"web_search", "local_reference_search"} <= gives and "read_file" not in gives
    assert {tool for tool, adapter in registry.items() if NamedText in getattr(adapter, "result_input_types", {}).values()} == {
        "web_search", "local_reference_search"}
