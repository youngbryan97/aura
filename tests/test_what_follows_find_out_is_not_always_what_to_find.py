"""What follows "find out" is what to find unless the parse shows that it is not, and none of what was asked for is lost.

LIVE 29 November 2026 "Could you find out for certain and get back to me?" was searched for as "for certain and get back
to me". The first rule written for it took what the parse showed to be the instruction's object, and nothing else. Of
the 72 below it was right for 69, where taking what follows as it came is right for 32. It also lost 87 of 288 requests
for what is in THINGS, "look up 2048" among them, where none had been. A test of something else found that.

What is dropped now is only what is shown to say how or when, or what to do next, and only where that is all there is or
it is the last of it. It is right for 56 of the 72, worse for none, and loses none of THINGS or WHOLE, which were each written before
the rule they tried. "Find out when you can fish on the canal" is among them, where "you" is anybody.
"""
from __future__ import annotations

import re

import pytest

from core.language import search_request as search
from core.language.english_grammar import parse

pytestmark = pytest.mark.unit

#: What is said, and what of the instruction says what there is to find: "" where none of it does.
READ = (
    ('Could you find out for certain and get back to me?', ''),
    ('Can you find out when the museum opens?', 'when the museum opens'),
    ('Please find out and let me know.', ''),
    ('look up the tide times for Whitby', 'the tide times for Whitby'),
    ('Could you look into it for me when you get a chance?', ''),
    ('search for a good bread recipe', 'a good bread recipe'),
    ('find out quickly please', ''),
    ('find out about the new bridge for me', 'the new bridge'),
    ('look into why the trains are late', 'why the trains are late'),
    ('google the weather in Leeds tomorrow', 'the weather in Leeds tomorrow'),
    ('search the web for cheap tents', 'cheap tents'),
    ('find out if the shop is open on Sunday', 'if the shop is open on Sunday'),
    ('find out when you can', ''),
    ('look it up later', ''),
    ('could you look that up for me please', ''),
    ('find out who won the race and how long it took', 'who won the race and how long it took'),
    ('find out as soon as you can', ''),
    ('google how to prune a rose', 'how to prune a rose'),
    ('find out by Friday', ''),
    ('search online for the history of the canal', 'the history of the canal'),
    ('find out for sure', ''),
    ('look into the noise the boiler makes', 'the noise the boiler makes'),
    ('find out what time low tide is', 'what time low tide is'),
    ('look up Ada Lovelace', 'Ada Lovelace'),
    ('find out, then come back to me', ''),
    ('find out which bus goes to the hospital', 'which bus goes to the hospital'),
    ('look into this carefully', ''),
    ('find out the opening hours and let me know', 'the opening hours'),
    ('could you google that for me', ''),
    ('find out exactly how many moons Saturn has', 'exactly how many moons Saturn has'),
    ('look into it properly', ''),
    ('find out where the nearest vet is', 'where the nearest vet is'),
    ('search for flights to Oslo in March', 'flights to Oslo in March'),
    ('please look into that and report back', ''),
    ('find out about it', ''),
    ('look up how bees make honey', 'how bees make honey'),
    ('find out why the sky is red at sunset', 'why the sky is red at sunset'),
    ('google it and send me the link', ''),
    ('find out about the strike and what it means for trains', 'the strike and what it means for trains'),
    ('find out in your own time', ''),
    ('find out how to bleed a radiator and refill it', 'how to bleed a radiator and refill it'),
    ('please find out without fuss', ''),
    ('google the opening times of the castle', 'the opening times of the castle'),
    ('look into it thoroughly and write to me', ''),
    ('find out whose boat sank and when it happened', 'whose boat sank and when it happened'),
    ('search the internet for second-hand pianos', 'second-hand pianos'),
    ('find out why bees swarm', 'why bees swarm'),
    ('would you find out and report back', ''),
    ('look up Mount Etna', 'Mount Etna'),
    ('find out slowly and carefully', ''),
    ('google when the clocks go back', 'when the clocks go back'),
    ("look them up when you've got a minute", ''),
    ('find out what the fine is for parking there', 'what the fine is for parking there'),
    ('look up the rules of croquet please', 'the rules of croquet'),
    ('look into how heat pumps work', 'how heat pumps work'),
    ('find out in the meantime', ''),
)
#: What is still read with more than there is to find, as it was before.
STILL_TOO_MUCH = (
    ('find out whether the ferry runs in winter and tell me', 'whether the ferry runs in winter'),
    ('look up the price of copper and write it down', 'the price of copper'),
    ('find out properly this time', ''),
    ('find out once you have finished', ''),
    ('google for waterproof boots', 'waterproof boots'),
    ('find out if you have time', ''),
    ("look up the bus times when you're free", 'the bus times'),
    ('find out from somebody who knows', ''),
    ('find out for real this time', ''),
    ('could you find out how old that oak is and text me', 'how old that oak is'),
    ('look up for me', ''),
    ('look up the name of the composer and spell it for me', 'the name of the composer'),
    ('find out whenever you like', ''),
    ('find out before we leave', ''),
    ('find out if there is a train after ten and call me', 'if there is a train after ten'),
    ('find out as best you can', ''),
)
#: Things there are to find, many of them beginning as what says how or when does.
THINGS = ['2048', '42', 'red', 'cheap and cheerful', 'Bam’s 83 or Kobe’s 81', '10 Downing Street', 'swimming', 'running shoes',
 'to be or not to be', 'Up', 'It', 'Before Sunrise', 'When Harry Met Sally', 'How to Train Your Dragon',
 'And Then There Were None', 'For Whom the Bell Tolls', 'Once Upon a Time in the West', 'If', 'Them', 'Quickly Kevin',
 'As You Like It', 'Because of Winn-Dixie', 'Ada Lovelace', 'blue whales', 'E=mc2', '3.14159', 'C++', 'AC/DC',
 'the Who', 'Whitby', 'jazz', 'slow cookers', 'early music', 'later Roman emperors', 'certain death', 'real tennis',
 'sure-footed ponies', "yesterday's papers", 'tomorrow never knows', 'you and me', 'me and my shadow',
 "what's the story morning glory", 'why not', 'please please me', 'let it be', 'get back', 'come together',
 'tell me why']
WITH = ['look up {}', 'google {}', 'search for {}', 'could you look up {}', 'please search the web for {}', 'look into {}']
#: Questions to be kept whole, where "you" is anybody and what begins some of them says how.
WHOLE = ['when you can fish on the canal', 'if you need a permit to camp there', 'where you can park near the station',
 'how you get to the island', 'whether you have to book', 'how to prune and water roses',
 'how to make and freeze soup', 'what you can about the strike', 'how often you should water a cactus',
 'when you have to pay council tax', 'the best way to clean and polish brass', 'if you can freeze hummus',
 'what happens when you mix bleach and vinegar', "why you shouldn't wake a sleepwalker",
 'how much you can carry on a ferry', 'what to say and do at a wake',
 'the film where they rob a bank and let the dog go', 'how long before you can drive after surgery',
 'in which year the bridge opened', 'for how long milk keeps', 'by whom the statue was made',
 'from where the river rises', 'as much as you can about otters', 'everything you can about otters',
 'more about otters', 'exactly when the shop shuts', 'roughly how far the moon is', 'precisely what a quark is',
 'the quickest route to Hull', 'later trains to Hull', "today's tides", 'again what the score was',
 'once and for all who wrote it', 'then who became king', 'also who directed it', 'properly what the rules say',
 'if it rains, whether the match goes on', 'on what day the fair starts', 'quickly how tall it is',
 'for certain who won']


@pytest.fixture(autouse=True)
def _parsed():
    if parse("find out when the museum opens") is None:
        pytest.skip("there is no parse of English on this machine")


def _as_it_came(said: str, monkeypatch) -> str:
    with monkeypatch.context() as as_it_was:
        as_it_was.setattr(search, "parse", lambda _text: None)
        as_it_was.setattr(search, "_HAS_ITS_OBJECT", re.compile(r"(?!)"))
        return search.read_search_request(said).query


@pytest.mark.parametrize(("said", "sought"), READ)
def test_what_there_is_to_find_is_read_from_how_the_sentence_is_put_together(said, sought):
    asked = search.read_search_request(said)
    assert asked.asked and asked.query.lower() == sought.lower()


@pytest.mark.parametrize(("said", "sought"), STILL_TOO_MUCH)
def test_where_it_is_still_read_with_too_much_it_has_all_there_is_to_find(said, sought):
    query = search.read_search_request(said).query
    assert query and sought.lower() in query.lower()


def test_it_is_right_where_it_was_and_for_more(monkeypatch):
    cases = READ + STILL_TOO_MUCH
    was = {said for said, sought in cases if _as_it_came(said, monkeypatch).lower() == sought.lower()}
    assert len(cases) == 72 and len(was) == 32 and was < {said for said, _sought in READ}


@pytest.mark.parametrize("asked", WITH)
def test_none_of_what_there_is_to_look_up_is_lost_or_changed(asked):
    read = {thing: search.read_search_request(asked.format(thing)).query for thing in THINGS}
    # "It" and "Them" alone only point back, as they did.
    assert {thing: query for thing, query in read.items() if query.lower() != thing.lower()} == {
        thing: "" for thing in THINGS if search.only_points_back(thing)}


@pytest.mark.parametrize("asked", ["find out {}", "could you find out {}", "please find out {}", "look up {}", "google {}"])
def test_no_question_is_lost_or_cut(asked):
    words = re.compile(r"[a-z0-9']+")
    read = {question: search.read_search_request(asked.format(question)).query for question in WHOLE}
    assert [one for one, query in read.items() if words.findall(query.lower()) != words.findall(one.lower())] == []


def test_with_nothing_to_find_in_it_what_to_find_is_in_the_rest_of_what_was_said():
    said = "I've always wondered how tall that church is. Could you find out for certain and get back to me?"
    assert search.read_search_request(said).query == "I've always wondered how tall that church is"
    assert search.read_search_request("Please find out and let me know.", "How tall is that church?").query == "How tall is that church?"


def test_where_there_is_no_parse_it_is_read_as_it_was(monkeypatch):
    monkeypatch.setattr(search, "parse", lambda _text: None)
    assert search.read_search_request("find out when the museum opens").query == "when the museum opens"
    assert search.read_search_request("google it").query == ""
