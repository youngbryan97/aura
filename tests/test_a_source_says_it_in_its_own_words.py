"""Whether a source says what a claim says, read from the parts of its sentences (core/epistemics/what_a_source_says_of_it.py).

On 20 December 2026 none of 30 claims looked up through her own search was settled: her checker knew a claim only in the claim's
own words. The sentences here are of two sorts: ones that say it another way, and ones that only look as if they did.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.epistemics.what_a_source_says_of_it import what_a_source_says_of_it

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("claim", "sentence"), [
    ("the Titanic sank in 1912", "On April 15, 1912, the Titanic sank after striking an iceberg."),
    ("the Titanic sank in 1912", "In the war, the Titanic sank in 1912."),
    ("Canberra is the capital of Australia", "Canberra is the federal capital of Australia."),
    ("Sydney is the capital of Australia", "Sydney, the capital of Australia, is large."),
    ("penguins are birds", "Penguins are flightless marine birds belonging to the order Sphenisciformes."),
    ("penguins are birds", "Penguins are a group of flightless semi-aquatic sea birds which live in the Southern Hemisphere."),
    ("the emperor penguin is a bird", "The emperor penguin is a species of bird."),
    ("Alexander Fleming discovered penicillin", "Penicillin was discovered by Alexander Fleming."),
    ("Alexander Fleming discovered penicillin", "Alexander Fleming is best known for his discovery of penicillin in 1928."),
    ("Alexander Fleming discovered penicillin", "The discovery of penicillin by Alexander Fleming changed medicine."),
    ("Guernica was painted by Pablo Picasso", "Guernica is a large 1937 oil painting by Spanish artist Pablo Picasso ."),
    ("the Berlin Wall fell in 1989", "The fall of the Berlin Wall on November 9, 1989, marked a turn."),
    ("Neil Armstrong walked on the Moon in 1969", "On July 20, 1969, Neil Armstrong became the first person to walk on the moon."),
    ("the Amazon flows into the Atlantic Ocean", "The Amazon flows through Brazil and into the Atlantic Ocean."),
    ("the Great Wall of China is in China", "The Great Wall of China is a series of fortifications in China."),
    ("Mount Everest is 8,849 metres tall", "Mount Everest is 8,848.86 m (about 29,032 ft) tall."),
])
def test_a_source_may_say_it_in_its_own_words(claim, sentence):
    said, quote = what_a_source_says_of_it(claim, sentence)
    assert said == "holds" and quote in sentence


@pytest.mark.parametrize(("claim", "sentence"), [
    ("the Titanic sank in 1912", "The Titanic did not sink in 1912."),
    ("the Titanic sank in 1921", "On April 15, 1912, the Titanic sank after striking an iceberg."),
    ("the Berlin Wall fell in 1979", "The fall of the Berlin Wall in 1989 marked the end of an era."),
    ("Sydney is the capital of Australia", "Sydney is not the capital of Australia."),
    ("Sydney is the capital of Australia", "Canberra is the capital of Australia."),
    ("Mount Everest is 7,200 metres tall", "Mount Everest is 8,849 metres tall."),
    ("penguins are fish", "No penguin is a fish."),
    ("Pluto is a planet", "Pluto is not a planet."),
    ("the Amazon flows into the Pacific Ocean", "The Amazon does not flow into the Pacific Ocean."),
])
def test_a_source_may_say_otherwise(claim, sentence):
    assert what_a_source_says_of_it(claim, sentence)[0] == "refuted"


@pytest.mark.parametrize(("claim", "text", "expected"), [
    ("The monument is 20 metres tall", "The monument is not 10 metres tall.", None),
    ("The monument is 20 metres tall", "The monument is not 20 metres tall.", "refuted"),
    ("The monument is 20 metres tall", "The monument is not 20.2 metres tall.", None),
    ("The monument is 20.2 metres tall", "The monument is 20 metres tall.", None),
    ("The monument is 20.2 metres tall",
     "The monument is 10 metres tall. The monument is 20 metres tall.", None),
    ("The monument is 20.2 metres tall", "The monument is 10 metres tall.", "refuted"),
    ("The monument is 20 metres tall",
     "The monument is 20 metres tall. The monument is 10 metres tall.", None),
    ("The monument is 20 metres tall",
     "The monument is 20 metres tall. The monument is not 20 metres tall.", None),
    ("The monument is 20 metres tall",
     "The monument is 20 metres tall. The monument is not 10 metres tall.", "holds"),
    ("The route is 2.5 million metres long", "The route is 2500000 metres long.", "holds"),
    ("The route is 2.5 million metres long", "The route is 250000 metres long.", "refuted"),
    ("The route is 2500000 metres long", "The route is 2.5 million metres long.", None),
    ("The route is 2.5 million metres long", "The route is about 2.5 million metres long.", None),
])
def test_a_measured_claim_requires_consistent_evidence_about_its_value(claim, text, expected):
    verdict, quote = what_a_source_says_of_it(claim, text)
    assert verdict == expected
    assert bool(quote) == (expected is not None)


@pytest.mark.parametrize(("claim", "sentence"), [
    # Whose word it is, or whether anybody's.
    ("the Titanic sank in 1912", "Smith claimed that the Titanic sank in 1912."),
    ("the Titanic sank in 1912", "According to legend, the Titanic sank in 1912."),
    ("the Titanic sank in 1912", "In the novel, the Titanic sank in 1912."),
    ("the Titanic sank in 1912", "Did the Titanic sink in 1912?"),
    ("the Titanic sank in 1912", "If the Titanic sank in 1912, the film is wrong."),
    ("the Titanic sank in 1912", "The Titanic might have sunk in 1912."),
    ("Alexander Fleming discovered penicillin", "The discovery of penicillin by Alexander Fleming is a myth."),
    ("Alexander Fleming discovered penicillin", "Alexander Fleming denied his discovery of penicillin."),
    ("Alexander Fleming discovered penicillin", "Alexander Fleming's alleged discovery of penicillin is disputed."),
    ("the Amazon flows into the Pacific Ocean", "The Amazon could never have flowed into the Pacific Ocean."),
    # Of what.
    ("the Titanic sank in 1912", "The Titanic's sister ship sank in 1912."),
    ("the Titanic sank in 1912", "A model of the Titanic sank in 1912."),
    ("Alexander Fleming discovered penicillin", "Alexander Fleming discovered penicillin resistance."),
    ("Alexander Fleming discovered penicillin", "Ernst Chain praised Alexander Fleming for his discovery of penicillin."),
    ("Guernica was painted by Pablo Picasso", "Pablo Picasso was painted by Guernica."),
    ("Guernica was painted by Pablo Picasso", "Guernica is a copy of a painting by Pablo Picasso."),
    ("the Tokyo Tower is in France", "The Tokyo Tower is a replica of a tower in France."),
    ("Canberra is the capital of Australia", "Perth is the capital of Western Australia."),
    ("Sydney is the capital of Australia", "Sydney is the capital of Australia's film industry."),
    # How many, how much, when, and on what condition.
    ("penguins are birds", "Some penguins are birds."),
    ("the aviary is a bird", "The aviary is a collection of birds."),
    ("Marie Curie won two Nobel Prizes", "Marie Curie won a Nobel Prize."),
    ("Mount Everest is 8,849 metres tall", "Mount Everest is over 8,849 metres tall."),
    ("Canberra is the capital of Australia", "Canberra is a former capital of Australia."),
    ("Sydney is the capital of Australia", "Sydney was the capital of Australia."),
    ("the Eiffel Tower opened in 1889", "The Eiffel Tower opened before 1889."),
    ("Vesuvius erupted in 1944", "Vesuvius erupted in 79. Vesuvius erupted in 1631."),
    ("water boils at 80 degrees Celsius", "At high altitude, water boils at 80 degrees Celsius."),
    ("water boils at 80 degrees Celsius", "When the pressure is low, water boils at 80 degrees Celsius."),
])
def test_what_only_looks_like_it_leaves_the_claim_open(claim, sentence):
    assert what_a_source_says_of_it(claim, sentence) == (None, "")


@pytest.mark.parametrize(("claim", "sentence"), [
    ("the canal opened in 1914", "The army took over the work in 1904 and opened the canal in 1914."),
    ("the ship sank in 1915", "The ship was sunk by a submarine in 1915."),
    ("the Brooklyn Bridge opened in 1883", "Opened on May 24, 1883, the Brooklyn Bridge was the first crossing of the river."),
    ("the Halifax disaster occurred in 1917", "The Halifax disaster was an explosion that occurred on 6 December 1917."),
    ("Mary Shelley wrote Frankenstein", "Mary Shelley was an English novelist who wrote Frankenstein."),
    ("Paris is the capital of France", "Paris is the capital and largest city of France."),
    ("Neptune is a planet", "Neptune is the eighth planet."),
])
def test_what_english_says_without_the_claims_own_form(claim, sentence):
    """What was opened opened, what "was an explosion that occurred" occurred, and one "the" holds for both its nouns."""
    assert what_a_source_says_of_it(claim, sentence)[0] == "holds"


@pytest.mark.parametrize(("claim", "sentence"), [
    ("the canal opened in 1914", "The army did not open the canal in 1914."),
    ("the letter wrote in 1914", "The army wrote the letter in 1914."),
    ("the Halifax disaster occurred in 1917", "The Halifax disaster was not an explosion that occurred in 1917."),
    ("the bridge opened in 1883", "The bridge was a copy of a tower that opened in 1883."),
    ("the bridge opened in 1883", "If opened in 1883, the bridge was the first."),
    ("the bridge opened in 1883", "Opened in 1883, the bridge might have been the first."),
    ("Nice is the capital of France", "Nice is the capital of fashion and a city of France."),
    ("Nice is the capital of France", "Nice is the capital and a city of France."),
])
def test_what_english_does_not_say(claim, sentence):
    assert what_a_source_says_of_it(claim, sentence)[0] is None


@pytest.mark.parametrize(("claim", "text", "expected"), [
    ("The Golden Gate Bridge opened in 1937", "The bridge opened to the public on May 27, 1937.", "holds"),
    ("The Golden Gate Bridge opened in 1951", "The bridge opened to the public on May 27, 1937.", "refuted"),
    ("The Golden Gate Bridge opened in 1937", "The Golden Gate Bridge is in California. It opened in 1937.", "holds"),
    ("The Golden Gate Bridge opened in 1937", "Opened in 1937, the bridge spans the strait.", "holds"),
    # Each of these is of something else, or may be.
    ("The Golden Gate Bridge opened in 1936", "The Bay Bridge is longer. It opened in 1936.", None),
    ("The Golden Gate Bridge opened in 1936", "The Bay Bridge is longer. The bridge opened in 1936.", None),
    ("The Golden Gate Bridge opened in 1936", "The old bridge opened in 1936.", None),
    ("The Golden Gate Bridge opened in 1936", "The Golden Gate Bridge is long. \"The ferry is slow.\" It opened in 1936.", None),
    ("The Golden Gate Bridge opened in 1936", "The Golden Gate Bridge is long.\nIt opened in 1936.", None),
    ("The Golden Gate Bridge opened in 1936", "The Golden Gate Bridge and the tunnel are long. They opened in 1936.", None),
    ("The Bay Bridge opened in 1937", "The bridge opened to the public on May 27, 1937.", None),
])
def test_an_article_calls_its_own_subject_by_other_names(claim, text, expected):
    assert what_a_source_says_of_it(claim, text, title="Golden Gate Bridge")[0] == expected


def test_a_title_without_its_article_is_not_guessed():
    assert what_a_source_says_of_it("The Golden Gate Bridge opened in 1937", "It opened in 1937.") == (None, "")


@pytest.mark.parametrize(("claim", "text", "expected"), [
    ("octopuses have two hearts", "Octopuses have eight arms. They have three hearts.", "refuted"),
    ("octopuses have three hearts", "Octopuses have eight arms. They have three hearts.", "holds"),
    ("octopuses have two hearts", "Octopuses have over two hearts.", None),
    ("octopuses have two hearts", "Octopuses have fewer than two hearts.", None),
    ("octopuses have two hearts", "Octopuses have two large hearts.", None),
    ("octopuses have two hearts", "Octopuses have two hearts. Octopuses have three hearts.", None),
    ("octopuses have two hearts", "Squid have three hearts.", None),
    ("octopuses have two hearts", "Octopuses have three arms.", None),
])
def test_how_many_of_a_thing_it_has(claim, text, expected):
    assert what_a_source_says_of_it(claim, text, title="Octopus")[0] == expected


def test_a_page_that_says_both_settles_nothing():
    assert what_a_source_says_of_it("Pluto is a planet", "Pluto is a planet. Pluto is not a planet.") == (None, "")


def test_a_check_reads_each_page_off_the_event_loop(monkeypatch):
    """Her grammar does not load on an event loop: the first check of a process kept every source as deciding nothing."""
    from core.epistemics.epistemic_reach import EpistemicReachEngine, check_asked
    from core.epistemics.what_she_has_verified import SourceReading

    where = []

    class Page:
        NAME = url = "https://en.wikipedia.org/wiki/Titanic"

        def is_permitted(self, _policy):
            return True

        async def lookup_material(self, _gateway, _terms, *, claim):
            return SourceReading.from_material("On April 15, 1912, the Titanic sank in the Atlantic.", self.url)

    judge = EpistemicReachEngine.judge

    def watched(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            where.append("on the loop")
        except RuntimeError:
            where.append("off it")
        return judge(*args, **kwargs)

    monkeypatch.setattr(EpistemicReachEngine, "judge", staticmethod(watched))
    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    read, = check_asked("the Titanic sank in 1912", timeout_s=60, reach=EpistemicReachEngine(gateway=gateway, sources=[Page()]))
    assert where == ["off it"] and read.verdict == "SUPPORTED"
