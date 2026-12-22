"""The lessons her pointing reader is taught from say what they mean to, and a tool that is left out is left out of all of them."""
from __future__ import annotations

import random

import pytest

from core.cognition.reading_a_request import ASKED, WAITS
from tools import teach_her_to_point as school


@pytest.fixture(scope="module")
def material():
    return school._material()


def test_every_mark_is_on_words_of_its_line_and_answers_a_declared_question(material):
    taught, requests, *_ = material
    for row in requests:
        one = taught[row["tool"], row["action"]]
        assert set(row["given"]) <= set(one.asked_for), row
        assert all(value in one.one_of[name] for name, value in row.get("chosen", {}).items()), row
        places = [tuple(at) for at in row["given"].values()]
        assert all(0 <= start < end <= len(row["said"]) and row["said"][start:end].strip() for start, end in places), row


def test_a_round_asks_for_what_was_asked_and_for_nothing_else(material):
    taught, requests, nothing, beside, *_ = material
    films = ["She left before the rain came.", "Who told you that?"]
    round_of = school.lessons(taught, requests[-40:], nothing[:40], beside, [], [], films, random.Random(3))
    by_line: dict[str, set[str]] = {}
    for row in requests[-40:]:
        one = taught[row["tool"], row["action"]]
        chosen = {one.one_of[name][value] for name, value in row.get("chosen", {}).items()}
        by_line.setdefault(row["said"], set()).update(ASKED + sentence for sentence in (one.sentence, *chosen))
    asked_nothing = {row["said"] for row in nothing[:40]} | {row["said"] for row in beside if row["where"] != "round"} | set(films)
    singly = [one for one in round_of if one.said in by_line or one.said in asked_nothing]
    for one in singly:
        if one.question == WAITS:
            assert one.at is None and one.said in by_line
        elif one.question.startswith(ASKED):
            assert (one.at == (0, len(one.said))) == (one.question in by_line.get(one.said, ()))
        else:
            assert one.said in by_line
        if one.said in asked_nothing:
            assert one.at is None
    assert {one.said for one in singly} == set(by_line) | asked_nothing


def test_of_several_things_asked_at_once_each_is_marked_where_it_is_asked(material):
    _, requests, _, beside, *_ = material
    alone = {row["said"].rstrip(".").casefold() for row in requests}
    of_her = {row["said"].rstrip(".").casefold() for row in beside if row["where"] != "round"}
    kinds = set()
    for said, places in school._put_together(requests, beside, random.Random(3)):
        parts = [said[start:end] for _, (start, end) in places]
        assert all(part and row["said"].rstrip(".").casefold() in part.casefold() for part, (row, _) in zip(parts, places, strict=True)), said
        left = said
        for part in parts:
            left = left.replace(part, "", 1)
        kinds.add((len(parts), any(one in left.casefold() for one in of_her)))
        assert not any(one in left.casefold() for one in alone if len(one) > 30), said
    assert kinds == {(1, True), (2, False), (3, False), (2, True), (3, True)}


def test_what_a_request_waits_for_is_marked_and_what_only_sounds_like_it_is_not(material):
    _, requests, _, _, waits, _ = material
    met = {True: 0, False: 0}
    for row, said, moved, held in school._made_to_wait(requests, waits, random.Random(3)):
        words = {one["said"].casefold(): one["waits"] for one in waits}
        assert held is None or words[said[held[0]:held[1]].casefold()]
        assert held is not None or not any(said.casefold().startswith(one + ", ") for one, is_one in words.items() if is_one)
        for start, end in row["given"].values():
            assert said[start + moved:end + moved].casefold() == row["said"][start:end].casefold(), said
        met[held is not None] += 1
    assert min(met.values()) > 50


def test_a_name_at_the_end_of_a_request_can_be_followed_by_what_it_waits_for(material):
    _, requests, _, _, waits, _ = material
    named = [row for row in requests if row["said"] in ("Open Krita", "open Krita", "Close Blender", "Shut Final Draft")]
    drawn = [row for row in requests if row["said"] == "Generate a picture of a fox curled up in the snow"]
    assert named and drawn
    later = [one for one in waits if one["waits"] and one["where"] != "before"]
    ended = [said for seed in range(40) for _, said, _, held in school._made_to_wait(named, later, random.Random(seed))
             if held is not None and held[1] == len(said)]
    assert ended
    # What is drawn may be drawn "in the snow at six": there it is not plain, and it is not taught.
    assert not [said for seed in range(40) for _, said, _, held in school._made_to_wait(drawn, later, random.Random(seed)) if held[0]]


def test_forbidding_one_act_asks_for_no_other_of_the_same_tool(material):
    taught, requests, _, beside, *_ = material
    frames = [{"said": "Don't {}", "asks": False}, {"said": "Please {}", "asks": True}]
    opening = [row for row in requests if row["action"] == "open_app"]
    made = school.lessons(taught, opening, [], beside, [], frames, [], random.Random(3))
    closing = ASKED + taught["sovereign_terminal", "close_app"].sentence
    assert [one for one in made if one.question == closing and one.said.startswith("Don't")]
    assert not [one for one in made if one.question == closing and one.at is not None]


def test_the_same_words_are_met_asked_and_not_asked(material):
    _, requests, _, _, _, frames = material
    met = {True: 0, False: 0}
    for row, said, moved, asks in school._put_round(requests, frames, random.Random(3)):
        met[asks] += 1
        assert said[moved:].casefold().startswith(row["said"].rstrip(".!").casefold())
        assert said[:moved].startswith(("Don't forget", "Don't wait", "Don't argue", "Don't worry")) == (asks and said.startswith("Don't"))
    assert min(met.values()) > 300


def test_tools_left_out_are_in_no_lesson():
    taught, requests, nothing, *_ = school._material({"speak", "notify_user"})
    assert not {tool for tool, _ in taught} & {"speak", "notify_user"}
    assert not [row for row in (*requests, *nothing) if row.get("tool") in ("speak", "notify_user")]


def test_the_film_lines_kept_back_are_never_taught():
    taught, kept_back = set(school.said_in_films()), set(school.said_in_films(kept_back=True))
    assert len(taught) > 100_000 and len(kept_back) > 10_000
    assert not taught & kept_back


def test_a_line_named_by_its_number_is_taught_in_its_own_words_and_none_that_is_kept_back(monkeypatch, tmp_path):
    films = tmp_path / "films.txt"
    films.write_text("L7 +++$+++ u0 +++$+++ m0 +++$+++ ANN +++$+++ Put it  on.\nL9 +++$+++ u1 +++$+++ m0 +++$+++ BO +++$+++ No.\n", encoding="utf-8")
    monkeypatch.setattr(school, "FILMS", films)
    row, written = {"film": "L7", "tool": "notify_user", "action": ""}, {"said": "Keep it.", "tool": "speak", "action": ""}
    assert school._from_films([row, written]) == [{"said": "Put it on.", "tool": "notify_user", "action": ""}, written]


def test_no_line_that_is_kept_to_be_tried_on_is_taught():
    kept = set(school.said_in_films(kept_back=True))
    numbered = [row for row in school.lines_of("nothing.jsonl") if "film" in row]
    assert kept and numbered and not kept & {row["said"] for row in school._from_films(numbered)}
