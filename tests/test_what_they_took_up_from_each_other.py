"""What two people took up from each other is read from what they said, not asked of her model.

The corpus here is made up in the Cornell corpus's form, and her library and encoder are stand-ins: what is tested is
how the reader decides, on cases where the answer is known.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from core.conation import what_they_took_up_from_each_other as reader

U, A = "user", "assistant"

#: A conversation where both of them came back to a name she was told, and to an ordinary word.
NAMED = [
    (U, "We named the vacuum robot Zorbo. Zorbo is good at corners."),
    (A, "Zorbo sounds good. Does Zorbo get stuck under the sofa?"),
    (U, "Only once, under the bed."),
    (A, "Then Zorbo is doing good work."),
    (U, "Zorbo is the best purchase this year."),
]


def test_a_phrase_both_said_across_exchanges_is_taken_up():
    found = reader._taken_up(NAMED)

    assert found[("zorbo",)] == [0, 1, 3, 4]


def test_an_answer_repeating_its_question_is_not_taken_up():
    found = reader._taken_up([
        (U, "What is your favourite cheese?"),
        (A, "My favourite cheese is a sharp cheddar."),
        (U, "Nice."),
    ])

    assert ("favourite", "cheese") not in found
    assert ("cheese",) not in found


def test_what_one_of_them_said_alone_is_not_taken_up():
    found = reader._taken_up([(U, "Zorbo again."), (A, "Yes."), (U, "Zorbo and Zorbo.")])

    assert found == {}


def test_the_longest_way_of_saying_it_in_the_same_places_is_kept():
    found = reader._taken_up([
        (U, "The sock goblin struck."),
        (A, "The sock goblin is fast."),
        (U, "Okay."),
        (A, "Watch for the sock goblin."),
    ])

    assert ("the", "sock", "goblin") in found
    assert ("sock",) not in found and ("goblin",) not in found


def _corpus(folder, dialogues=2400):
    """Dialogues between two speakers in which both always come back to "good" and "the", and never say "zorbo",
    "admiral" or "telescope"."""
    rng = random.Random(7)
    filler = ["we", "should", "go", "now", "maybe", "later", "it", "was", "fine", "okay", "sure", "then"]
    lines, talks, number = [], [], 1
    for dialogue in range(dialogues):
        ids = []
        for line in range(8):
            words = rng.sample(filler, 5) + (["good"] if line % 3 == 0 else []) + ["the", "thing"]
            speaker = f"u{2 * dialogue + line % 2}"
            lines.append(f"L{number} +++$+++ {speaker} +++$+++ m{dialogue} +++$+++ NAME +++$+++ {' '.join(words)}")
            ids.append(f"L{number}")
            number += 1
        talks.append(f"u{2 * dialogue} +++$+++ u{2 * dialogue + 1} +++$+++ m{dialogue} +++$+++ {ids!r}")
    (folder / "movie_lines.txt").write_text("\n".join(lines) + "\n", encoding="iso-8859-1")
    (folder / "movie_conversations.txt").write_text("\n".join(talks) + "\n", encoding="iso-8859-1")


@pytest.fixture()
def spoken(tmp_path, monkeypatch):
    _corpus(tmp_path)
    monkeypatch.setattr(reader, "SPOKEN", tmp_path)
    monkeypatch.setattr(reader, "_HELD", [])
    return reader._spoken()


def test_how_often_people_take_a_word_up_is_counted(spoken):
    good, stretches = spoken.taken_up("good", 40)
    zorbo, _ = spoken.taken_up("zorbo", 40)

    assert stretches > 0 and good / stretches > 0.5
    assert zorbo == 0


def _around(seed, near=None, spread=0.05):
    rng = random.Random(seed)
    base = near or [rng.gauss(0, 1) for _ in range(64)]
    return [x + rng.gauss(0, spread if near else 1) for x in base]


class _About:
    """Her library and encoder, stood in for: which phrases the library holds, the documents that hold them, and
    where her encoder puts each text."""

    def __init__(self, *, holds, company, around_near=None):
        self.holds, self.company, self.around_near = holds, company, around_near
        self.chance = [_around(100 + i) for i in range(21)]
        self.read_around: list[str] = []

    def store(self):
        def search(phrase, limit, as_written, deadline_s):
            return [SimpleNamespace(doc_id=i, title=f"{phrase} {i}") for i in range(len(self.company.get(phrase, [])))]

        return SimpleNamespace(holding=lambda phrase, up_to, deadline_s: min(up_to, self.holds.get(phrase, 0)), search=search)

    def _opening(self, doc_id, title):
        return title

    def meaning_space(self):
        return 1

    def _drawn_by_chance(self):
        return self.chance

    def _vectors(self, texts):
        self.read_around.append(texts[0])
        said = self.around_near or _around(999)
        out = [said]
        for title in texts[1:]:
            phrase, i = title.rsplit(" ", 1)
            out.append(self.company[phrase][int(i)])
        return out


def test_a_name_they_made_is_kept_and_an_ordinary_word_is_not(spoken):
    kept = reader.what_they_took_up(NAMED, about=_About(holds={}, company={}))

    assert [taken.phrase for taken in kept] == ["Zorbo"]
    assert kept[0].corpus_match is False
    assert (kept[0].first_by, kept[0].taken_up_by) == (U, A)


def test_citations_stay_bound_to_original_messages_when_blank_lines_are_skipped(spoken):
    messages = [*NAMED[:2], (U, " \n"), *NAMED[2:]]

    observation, = reader.what_they_took_up(messages, about=_About(holds={}, company={}))

    assert observation.said_in == (0, 1, 4, 5)
    assert all(observation.phrase in messages[index][1] for index in observation.said_in)


ADMIRAL = [
    (U, "My dog patrols the yard, so we call him the admiral."),
    (A, "The admiral takes his rounds seriously."),
    (U, "Every hour, like a clock."),
    (A, "Then the admiral has earned a treat."),
]


def test_a_word_used_for_something_the_library_does_not_mean_by_it_is_theirs(spoken):
    coherent = _around(5)
    about = _About(holds={"the admiral": 40}, company={"the admiral": [_around(i, near=coherent) for i in range(21)]})

    kept = reader.what_they_took_up(ADMIRAL, about=about)

    assert [taken.phrase for taken in kept] == ["the admiral"]
    assert kept[0].corpus_match is True
    # What was said around it is read without it.
    assert all("admiral" not in text.casefold() for text in about.read_around)


def test_a_word_meant_as_the_library_means_it_is_only_the_subject(spoken):
    coherent = _around(5)
    about = _About(holds={"the admiral": 40}, company={"the admiral": [_around(i, near=coherent) for i in range(21)]},
                   around_near=coherent)

    assert reader.what_they_took_up(ADMIRAL, about=about) == []


def test_a_word_the_library_has_no_particular_sense_for_is_not_theirs(spoken):
    about = _About(holds={"the admiral": 40}, company={"the admiral": [_around(200 + i) for i in range(21)]})

    assert reader.what_they_took_up(ADMIRAL, about=about) == []


def test_nothing_is_read_without_the_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "SPOKEN", tmp_path / "missing")
    monkeypatch.setattr(reader, "_HELD", [])

    assert reader.what_they_took_up(NAMED, about=_About(holds={}, company={})) == []


def test_other_turns_can_leave_when_the_corpus_is_loading(monkeypatch):
    started, finish = Event(), Event()
    corpus = object()

    def load(_path):
        started.set()
        assert finish.wait(timeout=5)
        return corpus

    monkeypatch.setattr(reader, "_HELD", [])
    monkeypatch.setattr(reader, "_Spoken", load)
    with ThreadPoolExecutor(max_workers=2) as workers:
        loading = workers.submit(reader._spoken)
        try:
            assert started.wait(timeout=5)
            assert workers.submit(reader._spoken).result(timeout=2) is None
        finally:
            finish.set()
        assert loading.result() is corpus
    assert reader._spoken() is corpus


def test_her_model_is_not_asked():
    import inspect

    source = inspect.getsource(reader)
    assert "generate(" not in source and "brain" not in source


def test_the_reuse_record_cites_the_principal_and_exact_delivered_revisions(tmp_path, monkeypatch):
    from core.conversation.persistence import DeliveredExchange
    from core.conversation.shared_ground_observations import keep_observed_reuse
    from core.social.relational_memory import RelationalMemoryAuthority

    window = tuple(DeliveredExchange(f"e{i}", i, user[1], reply[1])
                   for i, (user, reply) in enumerate(zip(NAMED[:4:2], NAMED[1:4:2], strict=True), 1))
    authority = RelationalMemoryAuthority(tmp_path / "relational.json", encryption_key=b"a" * 32,
                                         legacy_paths=(), auto_provision_key=False)
    monkeypatch.setattr(reader, "what_they_took_up", lambda _messages: [
        reader.TakenUp("Zorbo", U, A, (0, 3), False, 0.001),
    ])
    assert keep_observed_reuse(window, principal="alice", session_id="desk", authority=authority) == 1
    assert keep_observed_reuse(window, principal="alice", session_id="desk", authority=authority) == 1
    record, = authority.query("alice", kinds=["shared_ground"])
    assert record.content == "Zorbo"
    assert record.metadata["session_id"] == "desk" and record.metadata["revision"] == 2
    assert record.provenance == "delivered_conversation_phrase_reuse"
    assert authority.query("another-principal", kinds=["shared_ground"]) == []
    assert "own making" not in record.metadata["context"]
