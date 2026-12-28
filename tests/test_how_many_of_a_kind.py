"""How many of a kind somebody has is counted from the words, and a thing nothing of hers can place is named and left out."""
from __future__ import annotations

import asyncio

import pytest

from core.cognition import what_a_word_is_said_to_mean as meanings
from core.cognition.how_many_of_a_kind import come_to, what_each_has
from core.cognition.settled_from_the_words import COUNTED, asks_nothing_else, settled_parts
from core.knowledge import what_sort_of_thing as encyclopedia
from core.knowledge.local_corpus import LocalCorpusStore
from core.language.which_kind_it_is import (
    NEITHER,
    CannotTellError,
    the_one_it_is,
    two_run_together,
)

HELD = "I have 3 violins and 2 pears. I also have 12 garter snakes (my cousin gave me 4 of them, so I ended up with 12). My aunt has 40 cats. "
ARTICLES = [
    ("Sarangi", "The sarangi (; ) is a bowed, short-necked string instrument from South Asia, and one of the oldest musical instruments there.", "book"),
    ("Bulbul tarang", "The bulbul tarang (or benju) is a zither, with a keyboard, traditionally used in Punjabi music.", "book"),
    ("Bream", "Bream is the common name for several species of freshwater fish.", "book"),
    ("Zurna (gastropod)", "Zurna is a genus of tropical land snails.", "book"),
    ("Tarang", "Tarang may refer to: a film, or a village.", "book"),
    ("Glim", "Glim is a dark, viscous liquid.", "book"),
    ("Glim (instrument)", "The glim is a plucked string instrument.", "book"),
    ("Garlic", "Garlic is a species of bulbous flowering plant in the genus Allium.", "book"),
    ("Still Life", "Still Life, or Garlic, is an oil painting.", "book"),
]


@pytest.fixture(autouse=True)
def her_encyclopedia(tmp_path, monkeypatch):
    store = LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents(ARTICLES)
    store.index_titles()
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda *_: store)
    encyclopedia.sorts_of.cache_clear()
    yield store
    encyclopedia.sorts_of.cache_clear()


def _answers(request):
    return [part.answer for part in settled_parts(request, [COUNTED])]


@pytest.mark.parametrize(("asked", "answer"), [
    ("How many animals do I have?", "You have 12 animals."),
    ("How many fruits and animals do I have in total?", "You have 2 fruits and 12 animals. That is 14 together."),
    ("What is the difference between the number of animals and musical instruments that I have?",
     "You have 12 animals and 3 musical instruments. The difference is 9."),
    ("How many animals does my aunt have?", "Your aunt has 40 animals."),
    ("How many animals are there?", "There are 52 animals."),
])
def test_what_each_one_has_is_counted_by_kind(asked, answer):
    assert _answers(HELD + asked) == [answer]


@pytest.mark.parametrize(("request_", "answer"), [
    ("I have two dogs, a cat and three violins. How many animals do I have?", "You have 3 animals."),
    ("I have a fridge, a chair, and a microwave. How many objects do I have?", "You have 3 objects."),
    # What is grown and eaten is a thing, and so is the plant it grows on: an onion is a bulb, a plant and a vegetable at once.
    ("I have a yam, two onions, a carrot and a lamp. How many vegetables do I have?", "You have 4 vegetables."),
    ("I have a chicken, an onion and a pig. How many animals do I have?", "You have 2 animals."),
    ("Ola bought two apples, a chair and five pears. How many pieces of fruit did she buy?", "Ola has 7 pieces of fruit."),
    ("I packed two shirts, a novel, a map and a jacket. How many items of clothing did I pack?", "You have 3 items of clothing."),
    ("I have three apple cores and a pear. How many fruits do I have?", "You have 1 fruit."),
    # A keyboard may be an instrument or not, and a synthesizer is one.
    ("I have 4 synthesizer keyboards, a violin and 9 cars. How many musical instruments do I have?", "You have 5 musical instruments."),
    # Crane and Chameleon are two constellations as well, side by side in the sky.
    ("I have 24 cranes, 3 chameleons and 40 cars. How many animals do I have?", "You have 27 animals, taking a crane to be an animal."),
    # A head of lettuce is one lettuce. It is no head of cattle, and an apple's core is no apple.
    ("I have a head of broccoli, two lettuce heads and three stalks of celery. How many vegetables do I have?", "You have 6 vegetables."),
    ("I have a lettuce head, a cow and two frogs. How many animals do I have?", "You have 3 animals."),
])
def test_a_count_is_read_in_words_as_in_figures(request_, answer):
    assert _answers(request_) == [answer]


def test_a_thing_whose_own_article_does_not_settle_it_is_named_and_not_left_out_in_silence():
    # The painting called by the same name is no vegetable, and that says nothing of the garlic.
    part, = settled_parts("I have a garlic, a pear, three lamps and two onions. How many vegetables do I have?", [COUNTED], unfinished=True)
    assert part.lacks == ("garlic",) and "1 garlic" in part.answer and "2 vegetables" in part.answer


@pytest.mark.parametrize("told", [
    "I sold 2 of the violins. How many musical instruments do I have?",
    "I have 5 boxes of drums. How many musical instruments do I have?",
    "I had 5 drums. How many musical instruments do I have?",
    "I also have 7 drums (I gave 3 of them away). How many musical instruments do I have?",
    "I also have 7 drums (I lost some). How many musical instruments do I have?",
    "I also have some drums. How many musical instruments do I have?",
    "If I have 7 drums, how many musical instruments do I have?",
    "We have 7 drums. How many musical instruments do I have?",
    "How many musical instruments did I have?",
    "How many musical instruments does my uncle have?",
    "I also have 3 violins. How many musical instruments do I have?",
])
def test_what_was_not_read_whole_is_left(told):
    assert _answers(HELD + told) == []


def test_what_somebody_has_whom_nobody_asks_about_need_not_be_read():
    assert _answers(HELD + "My uncle has some of the drums. How many musical instruments do I have?") == ["You have 3 musical instruments."]


@pytest.mark.parametrize(("thing", "kinds", "at"), [
    ("ford edge cars", ("animals", "cars"), 1), ("geese", ("animals", "cars"), 0), ("drums", ("animals", "musical instruments"), 1),
    ("violins", ("fruits", "cars"), NEITHER), ("dragonfruits", ("fruits", "cars"), 0),
])
def test_a_thing_is_placed_by_what_its_name_means(thing, kinds, at):
    assert the_one_it_is(thing, tuple((kind,) for kind in kinds)) == at


@pytest.mark.parametrize(("thing", "kinds"), [
    ("rubber ducks", ("animals",)), ("toy cars", ("cars",)), ("wooden owls", ("animals",)), ("stuffed bears", ("animals",)),
    ("drums", ("animals",)), ("keyboards", ("musical instruments",)), ("sruti boxes", ("musical instruments",)), ("zlorps", ("animals",)),
])
def test_what_a_name_does_not_settle_is_said_so(thing, kinds):
    with pytest.raises(CannotTellError):
        the_one_it_is(thing, tuple((kind,) for kind in kinds))


def test_a_word_is_two_only_where_it_is_not_one():
    assert two_run_together("dragonfruit") == ("dragon", "fruit") and two_run_together("recorders") == ()


@pytest.mark.parametrize(("name", "said"), [
    ("sarangi", "bowed short necked string instrument"), ("benju", "zither"), ("bream", "freshwater fish"),
    ("tarang", ""), ("nothing by this name", ""),
])
def test_an_article_says_what_its_subject_is(name, said):
    found, = encyclopedia.sorts_of((name,))
    assert [one.said for one in found] == ([said] if said else [])


@pytest.mark.parametrize(("held", "counted"), [
    ("5 sarangis", 5), ("5 benjus", 5), ("5 glims", 5),
])
def test_her_encyclopedia_places_what_wordnet_lacks(held, counted):
    asked = f"I have {held} and 2 pears. How many musical instruments do I have?"
    assert _answers(asked) == [f"You have {counted} musical instruments."]


def test_a_genus_of_snails_is_not_a_snail():
    told = what_each_has("I have 5 zurnas and 2 cats. How many animals do I have?")
    came, = come_to(told.problem())
    assert came.counts == [2] and came.left == [(5, "zurnas")]


ASKED = "I have 4 zlorps, 2 cats and 3 pears. How many animals do I have?"


def test_what_cannot_be_placed_is_named_and_is_not_an_answer():
    assert settled_parts(ASKED, [COUNTED]) == ()
    part, = settled_parts(ASKED, [COUNTED], unfinished=True)
    assert part.lacks == ("zlorp",) and "zlorp" not in part.beside and "cat" in part.beside
    assert part.answer == "You have 2 animals, counting everything but these, which are still to be placed: 4 zlorps."


@pytest.mark.parametrize(("meaning", "answer"), [
    ("a small burrowing mammal", "You have 6 animals, taking a zlorp to be a small burrowing mammal."),
    ("a kind of plucked lute", "You have 2 animals, taking a zlorp to be a kind of plucked lute."),
])
def test_told_what_the_word_means_she_finishes_the_count_herself(meaning, answer):
    part, = settled_parts(ASKED, [COUNTED], unfinished=True)
    known = part.told({"zlorp": meaning})
    assert known.answer == answer and known.on_trust and not known.lacks and "not checked" in known.scope


@pytest.mark.parametrize("meaning", ["", "something nice", "I do not know"])
def test_a_meaning_that_places_nothing_leaves_it_open(meaning):
    part, = settled_parts(ASKED, [COUNTED], unfinished=True)
    assert part.told({"zlorp": meaning}).lacks == ("zlorp",)


def _her_model_says(monkeypatch, says):
    prompts = []

    async def her_model(prompt, schema, _most):
        prompts.append(prompt)
        return schema(answer=next((said for word, said in says.items() if f" {word}?" in prompt), ""))

    async def nothing_there(*_args, **_kwargs):
        return []

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", her_model)
    monkeypatch.setattr("core.cognition.asking_her_sources.asked", nothing_there)
    return prompts


def test_only_what_the_word_means_is_asked(monkeypatch):
    prompts = _her_model_says(monkeypatch, {"zlorp": "A zlorp is a small burrowing mammal found in hedges."})
    assert asyncio.run(meanings.said_to_mean(["zlorp"], seen_in=["cat", "pear"])) == {"zlorp": "small burrowing mammal"}
    prompt, = prompts
    assert "how many" not in prompt.lower() and "4" not in prompt and "cat, pear" in prompt
    assert asyncio.run(meanings.said_to_mean([])) == {} == asyncio.run(meanings.said_to_mean([f"w{n}" for n in range(meanings.MOST + 1)]))
    assert len(prompts) == 1


@pytest.mark.parametrize("says", ["", "I am not sure what that is.", "You have 6 animals.", "It depends on the list."])
def test_a_sentence_that_does_not_say_what_the_thing_is_gives_no_meaning(monkeypatch, says):
    _her_model_says(monkeypatch, {"zlorp": says})
    known = asyncio.run(meanings.said_to_mean(["zlorp"]))
    part, = settled_parts(ASKED, [COUNTED], unfinished=True)
    assert part.told(known).lacks == ("zlorp",)


def test_a_meaning_her_library_contradicts_is_not_used(monkeypatch):
    async def thrown_out(*_args, **_kwargs):
        return "", "thrown out"

    async def nothing_there(*_args, **_kwargs):
        return []

    monkeypatch.setattr("core.cognition.asking_her_sources.consulted", thrown_out)
    monkeypatch.setattr("core.cognition.asking_her_sources.asked", nothing_there)
    assert asyncio.run(meanings.said_to_mean(["zlorp"])) == {}


def test_another_question_is_left_for_the_rest_of_the_reply():
    request = HELD + "How many animals do I have?"
    part, = settled_parts(request, [COUNTED])
    assert asks_nothing_else(request, [part]) and not asks_nothing_else(request + " Write me a poem about the sea.", [part])


def test_a_task_of_hers_reaches_it_by_its_registered_way():
    from core.cognition.invoking_herself import Concern, available_ways
    from core.cognition.native_problem import work_out_native_directive

    goal = HELD + "How many animals do I have?"
    ready, _ = available_ways(Concern(goal, "something to work out", task="taking stock of the shed"))
    assert COUNTED.producer in {way.name for way in ready}
    came_to = asyncio.run(work_out_native_directive(goal, within_s=20.0))
    assert came_to.complete and came_to.receipt["answer"] == "12" and came_to.receipt["way"] == COUNTED.producer


@pytest.mark.parametrize(("beside", "kind"), [
    (["tambourine", "goat", "cow"], "musical_instrument"), (["goat", "cow"], "animal"), (["tambourine", "antelope"], None)])
def test_a_word_that_means_two_things_goes_with_its_own_kin(beside, kind):
    """Beside a drum and an antelope a bongo may be either, and nobody can tell which was meant."""
    from core.language.what_a_word_names import is_a, nearest_among

    sense = nearest_among("bongo", beside)
    assert sense is None if kind is None else is_a(sense, kind)


def test_a_search_that_did_not_finish_places_nothing(monkeypatch):
    """On a busy machine a count came out wrong, with a thing left out whose article had not been reached (27 December 2026)."""
    from core.cognition.which_of_the_kinds_it_is import _placed
    from core.language.which_kind_it_is import CannotTellError

    def out_of_time(*_args, **_kwargs):
        raise TimeoutError

    monkeypatch.setattr(LocalCorpusStore, "search", out_of_time)
    with pytest.raises(CannotTellError):
        _placed("glims", (("musical instruments",),), {})
