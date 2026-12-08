"""What an app asked for keeps is read from what was asked by her own readers, and her model fills in none of it
(core/making/what_an_app_keeps.py).

Her encoder and her entailment reader are stood in for here, so that what is done with what they read is what is tested.
How well they read is measured on requests written down before the reader was: see the module's own account.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.language.english_grammar import prewarm_english_grammar
from core.making import what_an_app_keeps as keeps
from core.making.kits import records_taken

_RUNS = ("Could you make me a little app for keeping track of my running: each run with its distance and time, my pace worked "
         "out, and how this week compares with last week?")
_FLAT = ("Three of us share a flat and nobody can work out who owes what. Can you make an app where we put in who paid for "
         "something, how much, and who it was for, and it tells us the fewest payments that settle everyone up?")
_FILMS = ("Could you make me a little app for keeping a list of films I want to watch, where I can mark the ones I've seen and "
          "give each a score out of five?")
_MEDICINES = "Make an app for keeping track of my medicines: each one's name, how many pills a day, and when I last took it."


@pytest.fixture(scope="module", autouse=True)
def _grammar():
    prewarm_english_grammar()


@pytest.fixture
def stand_ins(monkeypatch):
    """Her encoder reads a piece as the kind of field whose words are in it (``reads``), and as no part of what is kept
    where none are; her entailment reader bears out a sentence where the words of a pair in ``follows`` are both in it."""
    from core.cognition import what_a_sentence_asks
    from core.epistemics import what_her_record_refutes

    reads: dict[str, str] = {}
    follows: list[tuple[str, str]] = []
    seen: list[str] = []

    def nearness_to(texts, choices):
        names = list(choices)
        seen.extend(texts)

        def row(text):
            said = next((kind for words, kind in reads.items() if words in text.lower()), "not kept")
            return [0.9 if name == said else 0.1 for name in names]

        return np.array([row(text) for text in texts])

    def how_far_each_follows(premise, hypotheses):
        return [0.9 if any(a in h.lower() and b in h.lower() for a, b in follows) else -0.5 for h in hypotheses]

    monkeypatch.setattr(what_a_sentence_asks, "nearness_to", nearness_to)
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", how_far_each_follows)
    return reads, follows, seen


def _fields(kept, name):
    kind = next(k for k in kept.kinds if k["name"] == name)
    return {f["name"]: f["kind"] for f in kind["fields"]}


def test_each_thing_kept_is_read_with_its_fields_and_what_is_worked_out_is_set_aside(stand_ins):
    reads, follows, seen = stand_ins
    reads.update({"distance": "number", "time": "number", "pace": "worked out", "week": "worked out"})
    follows += [("run", "distance"), ("run", "time")]
    kept = keeps.read(_RUNS)
    assert kept is not None and [k["name"] for k in kept.kinds] == ["Run"]
    assert _fields(kept, "Run") == {"Run": "words", "Distance": "number", "Time": "number"}, \
        "each is called something, and what each is called is words where nothing read is"
    assert kept.worked == ["pace worked out", "how this week compares with last week"]
    assert not any("make" in text.lower() or "app" in text.lower() for text in seen), "the request itself is no piece of what is kept"


def test_who_did_something_points_at_the_people_kept(stand_ins):
    reads, follows, _seen = stand_ins
    reads.update({"who paid": "one person", "how much": "money", "who it was for": "many person", "settle": "worked out", "owes": "worked out"})
    follows += [("payment", "who paid"), ("payment", "how much"), ("payment", "who it was for")]
    kept = keeps.read(_FLAT)
    assert kept is not None and [k["name"] for k in kept.kinds] == ["Payment", "Person"]
    fields = _fields(kept, "Payment")
    assert fields["Who paid for something"] == "one Person" and fields["Who it was for"] == "many People" and fields["How much"] == "money"
    assert "where we put in" not in " ".join(fields).lower(), "the asker's own doing is left off what is kept"
    taken = records_taken(kept.records())
    assert [f["kind"] for f in taken["kinds"][0]["fields"]].count("one Person") == 1, "the kit keeps a field that points at the people kept"


def test_the_askers_doing_is_left_off_only_where_something_is_done_to_it(stand_ins):
    reads, follows, _seen = stand_ins
    reads.update({"seen": "yes or no", "score": "stars", "pills": "number", "took": "date", "name": "words"})
    follows += [("film", "seen"), ("film", "score"), ("medicine", "pills"), ("medicine", "took"), ("medicine", "name")]
    films = _fields(keeps.read(_FILMS), "Film")
    assert films.get("Seen") == "yes or no", "marking the ones seen keeps whether each was seen"
    assert any(name.startswith("Score") and kind == "stars" for name, kind in films.items()), "giving each a score keeps a score"
    medicines = _fields(keeps.read(_MEDICINES), "Medicine")
    assert any("took" in name.lower() and kind == "date" for name, kind in medicines.items()), "in when I last took it, the doing is what is kept"


def test_nothing_is_read_where_nothing_borne_out_is_kept(stand_ins):
    reads, _follows, _seen = stand_ins
    reads.update({"distance": "number", "time": "number"})
    assert keeps.read(_RUNS) is None, "a field her entailment reader does not bear out of any thing is kept of none"
    assert keeps.read("Could you make me an app that tells me a joke?") is None


def test_a_field_pointing_at_what_is_not_kept_is_left_out():
    from core.making.kits import RecordField, RecordKind, Records

    lone = Records(kinds=[RecordKind(name="Trip", many="Trips", fields=[RecordField(name="Where", kind="words"), RecordField(name="Driver", kind="one Person")])])
    assert [f["name"] for f in records_taken(lone)["kinds"][0]["fields"]] == ["Where"]
    with pytest.raises(ValueError):
        RecordField(name="Colour", kind="a colour")


def test_what_one_thing_is_said_with_is_a_part_of_it_and_no_thing_kept(stand_ins):
    reads, follows, _seen = stand_ins
    reads.update({"total": "worked out", "pages": "number", "titles": "words", "owners": "words", "litres": "number", "kilometres": "number"})
    follows += [("book", "pages"), ("book", "titles"), ("book", "owners"), ("fill-up", "litres"), ("fill-up", "kilometres")]
    group = keeps.read("Could you make an app for my reading group: each book with its pages, and the total pages we've read this month?")
    assert [k["name"] for k in group.kinds] == ["Book"], "pages said as a book's are no thing kept, wherever else they are said"
    assert _fields(group, "Book").get("Pages") == "number" and any("total pages" in text for text in group.worked)
    swap = keeps.read("I run a small book swap. Keep the books with their titles and owners.")
    assert [k["name"] for k in swap.kinds] == ["Book"], "the books kept are not what is made, and their titles are theirs"
    assert {"Titles", "Owners"} <= set(_fields(swap, "Book"))
    fuel = keeps.read("Make me an app for my car: each fill-up with the litres and the kilometres driven.")
    assert [(k["name"], k["many"]) for k in fuel.kinds] == [("Fill-up", "Fill-ups")], "a name joined by a hyphen is kept whole"
    # "and the kilometres driven" is parsed as joined to the fill-up itself, not to its litres, and is not read as its.
    assert "Litres" in _fields(fuel, "Fill-up")


def test_a_thing_said_two_ways_is_one_and_which_one_points_at_it(stand_ins, monkeypatch):
    from core.epistemics import what_her_record_refutes

    reads, follows, _seen = stand_ins
    reads.update({"how much": "money", "total": "worked out"})
    follows += [("payment", "how much"), ("payment", "which child")]
    asked_of = what_her_record_refutes.how_far_each_follows
    # Kids are children and children kids, and both are people; a payment is none of them.
    same = {("kids", "children"), ("children", "kids"), ("kids", "people"), ("children", "people")}

    def how_far_each_follows(premise, hypotheses):
        if not premise.startswith("They are "):
            return asked_of(premise, hypotheses)
        said = premise.removeprefix("They are ").rstrip(".")
        return [1.0 if h.removeprefix("They are ").rstrip(".") == said or (said, h.removeprefix("They are ").rstrip(".")) in same else -0.9 for h in hypotheses]

    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", how_far_each_follows)
    kept = keeps.read("A pocket money app for my kids: each payment with which child and how much, and the total each child has had.")
    assert [(k["name"], k["many"]) for k in kept.kinds] == [("Payment", "Payments"), ("Child", "Kids")], \
        "my kids and which child are one thing, named as each was said"
    assert _fields(kept, "Payment").get("Which child") == "one Child", "which child points at one of them"
    assert _fields(kept, "Child") == {"Name": "words"}, "a thing kept that is people is called by a name"


def test_what_the_app_is_for_is_nothing_it_keeps_and_the_word_i_is_written_large(stand_ins):
    """Live, 5 December 2026 at 20:48: "an app for my cycling" gave each ride a field called Cycling, and "how far I went"
    was named "How far i went"."""
    reads, follows, _seen = stand_ins
    reads.update({"cycling": "words", "how far": "number", "date": "date", "this week": "worked out"})
    follows += [("ride", "cycling"), ("ride", "how far"), ("ride", "date")]
    kept = keeps.read("Could you make me an app for my cycling: each ride with how far I went and the date, and how far I've "
                      "ridden this week compared with last week?")
    assert kept is not None and [k["name"] for k in kept.kinds] == ["Ride"]
    assert _fields(kept, "Ride") == {"Ride": "words", "How far I went": "number", "Date": "date"}
    assert "how far I went" in kept.said()
    reads["what is in"] = "many words"
    follows.append(("recipe", "what is in"))
    pantry = keeps.read("Make me an app for my recipes with what is in each.")
    assert pantry is not None and [k["name"] for k in pantry.kinds] == ["Recipe"], "what the app is for is read where it names a thing kept"
    assert "many words" in _fields(pantry, "Recipe").values()


def test_each_of_us_doing_something_keeps_nothing_and_each_one_of_many_is_never_what_is_made(stand_ins):
    """BLIND v4, 5 December 2026: "we each add what we paid for" kept a thing called Add, and "I'd like an app with the
    singers, each rehearsal with who came", parsed with the rehearsal as a second thing liked, kept no rehearsals."""
    reads, follows, _seen = stand_ins
    reads.update({"what we paid for": "words", "shared between": "many person", "who came": "many person"})
    follows += [("payment", "what we paid for"), ("rehearsal", "who came")]
    reads["how much"] = "money"
    follows.append(("payment", "how much"))
    holiday = keeps.read("Four of us went on holiday. Make an app where we each add every payment with how much it was.")
    assert holiday is not None and [k["name"] for k in holiday.kinds] == ["Payment"]
    choir = keeps.read("We run a choir. I'd like an app with the singers, each rehearsal with who came, and how many rehearsals each "
                       "singer has been to.")
    assert choir is not None and "Rehearsal" in [k["name"] for k in choir.kinds]


def test_a_unit_set_off_by_commas_measures_what_was_said_before_it(stand_ins):
    """LIVE 6 December 2026: "each plant with how often it needs watering, in days, and the day I last watered it" was read
    with a field called Days, as words; so no field named the plants, and her model's tests and the kit's program named
    their fields two ways and were mended to each other, mend after mend."""
    reads, follows, _seen = stand_ins
    reads.update({"how often": "number", "days": "words", "last watered": "date", "need water": "worked out"})
    follows += [("houseplant", "how often"), ("houseplant", "days"), ("houseplant", "last watered")]
    kept = keeps.read("Could you make me an app for my houseplants: each plant with how often it needs watering, in days, and the "
                      "day I last watered it, and which ones need water today?")
    assert kept is not None and [k["name"] for k in kept.kinds] == ["Houseplant"]
    assert _fields(kept, "Houseplant") == {"Houseplant": "words", "How often it needs watering in days": "number",
                                           "Day I last watered it": "date"}
    # A phrase set off that is no unit is read as it was: "with a score" says a field of its own.
    reads.update({"title": "words", "score": "stars"})
    follows += [("book", "title"), ("book", "score")]
    books = keeps.read("Could you make an app for my books, each book with its title, with a score out of ten?")
    assert books is not None and _fields(books, "Book") == {"Title": "words", "Score out of ten": "stars"}


def test_what_the_asker_did_to_the_thing_is_kept_of_it_and_asked_for_by_when_it_is_a_day(stand_ins):
    """BLIND v10, 6 December 2026: "each filter with the machine it is in and when I last changed it" lost when it was last
    changed, which her encoder read as worked out. What the asker did to one thing is no sum of what is kept; "what we
    earned this month", done to nothing named, is."""
    reads, follows, _seen = stand_ins
    reads.update({"machine": "words", "last changed": "worked out"})
    follows += [("filter", "machine"), ("filter", "last changed")]
    kept = keeps.read("Make an app for my filters, each filter with the machine it is in and when I last changed it.")
    assert kept is not None and _fields(kept, "Filter") == {"Machine": "words", "When I last changed it": "date"}
    assert kept.worked == []
    reads.update({"venue": "words", "date": "date", "were paid": "money", "earned": "worked out"})
    follows += [("gig", "venue"), ("gig", "date"), ("gig", "were paid"), ("gig", "earned")]
    gigs = keeps.read("Our band plays gigs. Keep each gig with the venue, the date and what we were paid, and show what we "
                      "earned this month.")
    assert gigs is not None and "What we earned this month" not in _fields(gigs, "Gig")
    assert gigs.worked == ["what we earned this month"]


def test_a_pronoun_for_the_things_kept_is_said_of_one_where_a_field_is_held_against_what_was_asked(stand_ins):
    """"Each plant has when I last watered them" is no English: said of one plant, it is "watered it"."""
    reads, follows, _seen = stand_ins
    reads.update({"watered": "date"})
    follows += [("plant", "watered it")]
    kept = keeps.read("An app for my plants and when I last watered them.")
    assert kept is not None and _fields(kept, "Plant") == {"Plant": "words", "When I last watered them": "date"}


def test_where_a_thing_is_is_words_and_never_what_it_is_called(stand_ins):
    """BLIND v11: "where I bought it" was read as money, and once read as words, the bottle had no field it was called by."""
    reads, follows, _seen = stand_ins
    reads.update({"year": "number", "bought": "money"})
    follows += [("bottle", "year"), ("bottle", "bought")]
    kept = keeps.read("Could you make an app for my wine bottles: each bottle with the year and where I bought it?")
    assert kept is not None and _fields(kept, "Bottle") == {"Bottle": "words", "Year": "number", "Where I bought it": "words"}




def test_a_sentence_said_of_the_app_or_the_asker_is_no_field(stand_ins):
    """LIVE 6 December 2026: "Could you go on with the houseplants app? It still has no icon", worked into the plant keeper's
    design, gave each plant a field called Icon, and no field it was called by."""
    reads, follows, _seen = stand_ins
    reads.update({"distance": "number", "icon": "words", "partner": "many words"})
    follows += [("run", "distance"), ("run", "icon"), ("run", "partner")]
    kept = keeps.read("An app for my runs: each run with the distance.\nCould you go on with the runs app? It still has no icon. "
                      "My partner uses it too.")
    assert kept is not None and _fields(kept, "Run") == {"Run": "words", "Distance": "number"}
    # What is asked of each thing is still a field, whoever is said in it.
    reads.update({"paid": "one person"})
    follows += [("payment", "paid")]
    paid = keeps.read("Make an app for our payments, each payment with who paid.")
    assert paid is not None and "Who paid" in _fields(paid, "Payment")


def test_a_piece_that_says_which_is_no_statement_wherever_it_was_cut(stand_ins):
    """6 December 2026, over 199 requests read before: "which shoes I wore", cut to "I wore" where shoes are kept, was taken
    for a sentence said of the asker, and lost."""
    reads, follows, _seen = stand_ins
    reads.update({"kilometres": "number", "wore": "words"})
    follows += [("run", "kilometres"), ("run", "wore")]
    kept = keeps.read("An app for my running shoes: each run with the kilometres and which shoes I wore, and how many kilometres "
                      "each pair of shoes has done.")
    assert kept is not None and any("wore" in name.lower() for name in _fields(kept, "Run"))


def test_what_the_asker_did_over_a_while_is_worked_out_and_no_field_of_one(stand_ins):
    """BLIND v15, 6 December 2026: "how much I spent this week", read by her encoder as money, was kept of each shop."""
    reads, follows, _seen = stand_ins
    reads.update({"litres": "number", "cost": "money", "spent": "money"})
    follows += [("fill-up", "litres"), ("fill-up", "cost"), ("fill-up", "spent")]
    kept = keeps.read("An app for my car, each fill-up with the litres and the cost, and how much I spent last month.")
    assert kept is not None and _fields(kept, "Fill-up") == {"Fill-up": "words", "Litres": "number", "Cost": "money"}
    assert kept.worked == ["how much I spent last month"]
    # Not where what is said is no doing of the asker's, however the parse read it: "feed" was read as a verb, and "the
    # amount" as when it was done.
    reads.update({"amount": "number", "time": "number", "side": "words"})
    follows += [("feed", "amount"), ("feed", "time"), ("feed", "side")]
    fed = keeps.read("An app for my baby's feeds: each feed with the time, the amount, in millilitres, and which side.")
    assert fed is not None and "Amount in millilitres" in _fields(fed, "Feed")


def test_unrelated_nouns_with_the_same_suffix_keep_their_own_records(stand_ins):
    reads, follows, _seen = stand_ins
    reads.update({"route": "words", "title": "words"})
    follows += [("cart", "route"), ("each art", "title")]
    kept = keeps.read("Make me an app: each cart with its route, and each art with its title.")
    assert kept is not None
    assert {kind["name"] for kind in kept.kinds} == {"Cart", "Art"}


def test_which_one_of_the_things_kept_was_used_points_at_it_though_more_is_said_after(stand_ins):
    """BLIND v17, 7 December 2026: "which needles I used", where needles are kept, was read as worked out, because a verb
    came after it. Said of one of them, it points at one; "which pair is the most worn" asks which, and is worked out."""
    reads, follows, _seen = stand_ins
    reads.update({"size": "number", "rows": "number"})
    follows += [("needle", "size"), ("project", "rows"), ("project", "needles")]
    kept = keeps.read("An app for my knitting: each needle with its size, and each project with the rows and which needles "
                      "I used.")
    assert kept is not None
    assert any(f["kind"] == "one Needle" for f in next(k for k in kept.kinds if k["name"] == "Project")["fields"])
    worn = keeps.read("An app for my knitting: each needle with its size, and each project with the rows and which needle "
                      "is the most worn.")
    assert worn is not None
    assert not any(f["kind"].startswith(("one ", "many ")) for f in next(k for k in worn.kinds if k["name"] == "Project")["fields"])


def test_what_is_done_to_a_thing_again_and_again_is_due_by_its_own_number(stand_ins):
    """The plant keeper, 6 December 2026: each plant kept the day it was last watered and how often it needs watering, and
    nothing in the app watered it. Where both are asked, the records kit gives each a button that does it today."""
    reads, follows, _seen = stand_ins
    reads.update({"often": "number", "watered": "date"})
    follows += [("plant", "often"), ("plant", "watered")]
    kept = keeps.read("Make an app for my houseplants: each plant with its name, how often it needs watering in days, and "
                      "the day I last watered it.")
    assert kept is not None
    plant = next(k for k in kept.kinds if "plant" in k["name"].lower())
    days = next(f["name"] for f in plant["fields"] if f["kind"] == "number")
    last = next(f["name"] for f in plant["fields"] if f["kind"] == "date")
    assert plant.get("again") == {"field": last, "every": days, "says": "Watered"}
    assert records_taken(kept.records())["kinds"][0]["again"]["every"] == days
    # Where nothing says how often, nothing says when it is due.
    reads.update({"pot": "words"})
    follows += [("plant", "pot")]
    alone = keeps.read("Make an app for my houseplants: each plant with its pot and the day I last watered it.")
    assert alone is not None and "again" not in next(k for k in alone.kinds if "plant" in k["name"].lower())
    # A pace said in a unit is counted in days by her units; one said in less than a day has no day it is due.
    reads.update({"oiling": "number", "oiled": "date"})
    follows += [("pan", "oiling"), ("pan", "oiled")]
    pans = keeps.read("An app for my pans: each pan with how often it needs oiling, in weeks, and the day I last oiled it.")
    assert pans is not None and next(k for k in pans.kinds if k["name"] == "Pan")["again"]["days_each"] == 7
    hours = keeps.read("An app for my pans: each pan with how often it needs oiling, in hours, and the day I last oiled it.")
    assert hours is not None and "again" not in next(k for k in hours.kinds if k["name"] == "Pan")


def test_which_of_the_things_kept_is_most_is_worked_out_and_no_field(stand_ins):
    """BLIND v17, 6 December 2026: "which recipe is the quickest", read by her encoder as a number, was kept of each recipe.
    "My fastest lap" says most of one swim, and is a field of it."""
    reads, follows, _seen = stand_ins
    reads.update({"time": "number", "quickest": "number"})
    follows += [("recipe", "time"), ("recipe", "quickest")]
    kept = keeps.read("Make an app for my recipes, each recipe with the time it takes, and which recipe is the quickest.")
    assert kept is not None and not any("quickest" in name.lower() for name in _fields(kept, "Recipe"))
    assert kept.worked == ["is the quickest"]
    reads.update({"length": "number", "lap": "number"})
    follows += [("swim", "length"), ("swim", "lap")]
    swims = keeps.read("Make an app for my swims, each swim with the length of the pool and my fastest lap.")
    assert swims is not None and any("fastest" in name.lower() for name in _fields(swims, "Swim"))


def test_what_is_asked_of_one_by_a_pronoun_for_it_is_a_field_of_it(stand_ins):
    """BLIND v18, 7 December 2026: "how often it needs oiling, in days", read by her encoder as worked out, was set aside, and
    the pan was never oiled again in the app. What the app does ("and it works out who owes who") stays worked out."""
    reads, follows, _seen = stand_ins
    reads.update({"oiling": "worked out", "oiled": "date"})
    follows += [("pan", "oiling"), ("pan", "oiled")]
    kept = keeps.read("An app for my pans: each pan with how often it needs oiling, in days, and the day I last oiled it.")
    assert kept is not None and "How often it needs oiling in days" in _fields(kept, "Pan")
    assert kept.worked == []
    reads.update({"cooked": "one person", "cost": "money", "owes": "worked out"})
    follows += [("dinner", "cooked"), ("dinner", "cost"), ("dinner", "owes")]
    rota = keeps.read("Make me an app for our dinners: each dinner with who cooked and what it cost, and it works out who owes "
                      "who.")
    assert rota is not None and rota.worked == ["it works out who owes who"]


def test_one_and_many_of_a_thing_kept_are_as_english_says_them():
    """LIVE 7 December 2026 her film app said "Add a people" and "What the people is called", for the parse leaves "people" as
    its own lemma; and a series was kept as Serieses."""
    from core.language.english_grammar import LARGE, parse

    words = {t.text: t for t in parse("the films people tell me about, each series, and my geese", LARGE)}
    assert [keeps._one(words[w]) for w in ("people", "films", "geese")] == ["person", "film", "goose"]
    assert [keeps._many(words[w]) for w in ("people", "series")] == ["people", "series"]


def test_a_yes_or_no_said_as_something_done_to_each_is_ticked_where_each_is_shown(stand_ins):
    """LIVE 7 December 2026 her film app kept whether each film was watched, and it could be changed only in each one's form.
    What was done to one ("whether it has been fed") says whether it is done; what one is ("whether it is ripe") does not."""
    reads, follows, _seen = stand_ins
    reads.update({"name": "words", "fed": "yes or no", "ripe": "yes or no"})
    follows += [("goose", "name"), ("goose", "fed"), ("plum", "name"), ("plum", "ripe")]
    fed = keeps.read("Make me a little app for my geese: each goose with its name and whether it has been fed")
    assert fed is not None and [(k["name"], k["many"], k.get("done")) for k in fed.kinds] == [("Goose", "Geese", "Fed")]
    assert fed.records().kinds[0].done == "Fed"
    ripe = keeps.read("Make me a little app for my plums: each plum with its name and whether it is ripe")
    assert ripe is not None and [(k["name"], k.get("done")) for k in ripe.kinds] == [("Plum", None)]
